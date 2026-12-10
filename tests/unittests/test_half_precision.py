"""Half-precision engines against float32: geometry (angles, sampling grids) must not
be rounded to the engine dtype, so float16 dose tracks float32."""

import pytest
import torch

from pydosert import DoseEngine, PencilDepthEngine
from pydosert.data import BeamSequence, MachineConfig

SHAPE = (40, 44, 44)
SPACING = (3.0, 3.0, 3.0)
ISO = (60.0, 66.0, 66.0)


def _config() -> MachineConfig:
    return MachineConfig(
        tpr_20_10=0.73,
        number_of_leaf_pairs=80,
        leaf_widths=[5.0] * 80,
        mlc_transmission=0.0045,
        dlg_mm=0.5,
        penumbra_fwhm=[2.355, 2.355],
        head_scatter_amplitude=[0.09527, 1.0],
        head_scatter_sigma=[2.75288, 1.42451],
        head_scatter_ssd_mm=50.0,
        electron_contamination=[1.0326, 47.16, 10.46],
    )


def _sequence(device, dtype=torch.float32, seed=7) -> BeamSequence:
    """Four beams with collimator rotation and random modulated apertures."""
    seq = BeamSequence.create(
        gantry_angles_deg=torch.tensor([0.0, 90.0, 180.0, 270.0], device=device),
        number_of_leaf_pairs=80,
        open_field_size=80.0,
        field_size=(400, 400),
        iso_center=ISO,
        collimator_angles_deg=torch.tensor([15.0, 345.0, 0.0, 20.0], device=device),
        device=device,
        dtype=dtype,
        requires_grad=True,
    )
    with torch.no_grad():
        gen = torch.Generator(device=device).manual_seed(seed)
        seq.leaf_positions[..., 0].uniform_(-50.0, -5.0, generator=gen)
        seq.leaf_positions[..., 1].uniform_(5.0, 50.0, generator=gen)
        seq.mus.uniform_(0.5, 2.5, generator=gen)
        seq.jaw_positions[..., 0] = -45.0
        seq.jaw_positions[..., 1] = 55.0
    return seq


def _ct(device, insert_density: float = 1.6) -> torch.Tensor:
    """Water phantom with an air gap at the front and a heterogeneous insert."""
    ct = torch.ones((1, *SHAPE), device=device)
    ct[:, :, :5, :] = 0.0
    ct[:, 12:26, 14:22, 14:28] = insert_density
    return ct


def _engine(engine_cls, device, dtype=torch.float32):
    return engine_cls(
        _config(), kernel_size=21, dose_grid_spacing=SPACING, dose_grid_shape=SHAPE,
        beam_template=_sequence(device, dtype), auto_calibrate=False, device=device,
        dtype=dtype, conv_backend="fft", depth_threshold_mm=0.5,
    )


def _dose_and_grads(engine, ct, weights, chunk=2):
    """Dose and (leaf, MU) gradients of ``sum(dose * weights)`` via ``compute_dose``."""
    seq = _sequence(ct.device, engine.dtype)
    dose = engine.compute_dose(seq, ct, beam_chunk_size=chunk)
    (dose.float() * weights).sum().backward()
    return dose.detach().float(), seq.leaf_positions.grad.float(), seq.mus.grad.float()


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def _half_vs_float32(engine_cls, device):
    """float16 and float32 dose and gradients of the same plan and phantom."""
    ct = _ct(device)
    w = torch.randn((1, *SHAPE), device=device, generator=torch.Generator(device=device).manual_seed(1))
    full = _dose_and_grads(_engine(engine_cls, device), ct, w)
    half = _dose_and_grads(_engine(engine_cls, device, dtype=torch.float16), ct, w)
    return ct[0] > 0, full, half


@pytest.mark.parametrize("engine_cls", [DoseEngine, PencilDepthEngine])
def test_float16_tracks_float32_inside_the_patient(engine_cls, default_device):
    """Engine dtype float16: inside the phantom, dose and gradients stay close to
    float32. Measured 0.27 % of max with float32 geometry (0.95 % when angles and
    sampling grids were rounded to float16)."""
    if default_device.type != "cuda":
        pytest.skip("float16 engines are a GPU configuration")
    inside, (d32, gl32, gm32), (d16, gl16, gm16) = _half_vs_float32(engine_cls, default_device)
    assert torch.isfinite(d16).all() and torch.isfinite(gl16).all() and torch.isfinite(gm16).all()
    m = d32.abs().max()
    assert float((d16 - d32)[0][inside].abs().max() / m) < 5e-3
    assert _cos(gl16, gl32) > 0.999
    assert _cos(gm16, gm32) > 0.9999


@pytest.mark.parametrize("engine_cls", [DoseEngine, PencilDepthEngine])
def test_float16_tracks_float32_in_air_next_to_the_patient(engine_cls, default_device):
    """Air voxels next to the skin (excluded from gamma/DVH but in any whole-grid loss).

    Measured max error, % of max dose: DoseEngine 0.13; PencilDepthEngine 0.09 (6.9
    before float32 geometry, tissue-gated electron contamination, and excluding shallow
    out-of-field pencils from the central-axis kernel).
    """
    if default_device.type != "cuda":
        pytest.skip("float16 engines are a GPU configuration")
    inside, (d32, _, _), (d16, _, _) = _half_vs_float32(engine_cls, default_device)
    assert float((d16 - d32)[0][~inside].abs().max() / d32.abs().max()) < 3e-3


def test_shallow_pencils_take_neither_kernel(default_device):
    """A pencil shallower than depth_threshold_mm is excluded from the central-axis
    remainder as well as from the in-field branch (whose depth kernel is zero there),
    so it deposits nothing whichever side of the in-field threshold it falls."""
    engine = _engine(PencilDepthEngine, default_device)
    thr = engine.depth_threshold_mm
    depths = torch.tensor([[[[0.0, 0.5 * thr, thr, 3.0 * thr]]]], device=default_device)
    in_field = torch.tensor([[[[[True], [False], [False], [False]]]]], device=default_device)
    excluded = engine._remainder_excluded(in_field, depths)
    assert excluded.reshape(-1).tolist() == [True, True, False, False]
    engine.depth_threshold_mm = 0.0
    assert engine._remainder_excluded(in_field, depths) is in_field
