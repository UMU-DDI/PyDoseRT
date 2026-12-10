import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.absolute()))
from dataclasses import replace

import pytest
import torch
from pydosert import DoseEngine
from pydosert.exceptions import ShapeError
from pydosert.data import BeamSequence, MachineConfig


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def dose_engine(
    default_machine_config,
    default_ct_array_shape,
    default_resolution,
    default_beam_sequence,
    default_kernel_size,
    default_device,
    default_dtype,
):
    return DoseEngine(
        machine_config=default_machine_config,
        kernel_size=default_kernel_size,
        dose_grid_spacing=default_resolution,
        dose_grid_shape=default_ct_array_shape,
        beam_template=default_beam_sequence,
        device=default_device,
        dtype=default_dtype,
    )


@pytest.fixture
def default_ct_image(default_ct_array_shape, default_device, default_dtype):
    return torch.zeros((1, *default_ct_array_shape), device=default_device, dtype=default_dtype)


@pytest.fixture
def multi_beam_sequence(
    default_machine_config,
    default_field_size,
    default_iso_center,
    default_sid,
    default_device,
    default_dtype,
):
    return BeamSequence.create(
        gantry_angles_deg=[0.0, 90.0, 180.0, 270.0],
        number_of_leaf_pairs=default_machine_config.number_of_leaf_pairs,
        field_size=default_field_size,
        iso_center=default_iso_center,
        sid=default_sid,
        device=default_device,
        dtype=default_dtype,
    )


@pytest.fixture
def multi_beam_dose_engine(
    default_machine_config,
    default_ct_array_shape,
    default_resolution,
    multi_beam_sequence,
    default_kernel_size,
    default_device,
    default_dtype,
):
    return DoseEngine(
        machine_config=default_machine_config,
        kernel_size=default_kernel_size,
        dose_grid_spacing=default_resolution,
        dose_grid_shape=default_ct_array_shape,
        beam_template=multi_beam_sequence,
        device=default_device,
        dtype=default_dtype,
    )


# ---------------------------------------------------------------------------
# Output shape tests
# ---------------------------------------------------------------------------

def test_forward_fluence_maps_4d_output_shape(
    dose_engine, default_field_size, default_device, default_dtype, default_ct_image
):
    """forward() with 4D [B, G, H, W] fluence_maps produces correct dose shape."""
    B, G = 1, dose_engine.number_of_beams
    H, W = default_field_size
    fluence_maps = torch.ones(B, G, H, W, device=default_device, dtype=default_dtype)
    mus = torch.ones(B, G, device=default_device, dtype=default_dtype)

    dose = dose_engine.forward(
        leaf_positions=None,
        mus=mus,
        jaw_positions=None,
        density_image=default_ct_image,
        fluence_maps=fluence_maps,
    )

    assert dose.shape == (B, *dose_engine.dose_grid_shape)


def test_forward_fluence_maps_3d_output_shape(
    dose_engine, default_field_size, default_device, default_dtype, default_ct_image
):
    """forward() with 3D [B*G, H, W] fluence_maps produces correct dose shape."""
    B, G = 1, dose_engine.number_of_beams
    H, W = default_field_size
    fluence_maps = torch.ones(B * G, H, W, device=default_device, dtype=default_dtype)
    mus = torch.ones(B, G, device=default_device, dtype=default_dtype)

    dose = dose_engine.forward(
        leaf_positions=None,
        mus=mus,
        jaw_positions=None,
        density_image=default_ct_image,
        fluence_maps=fluence_maps,
    )

    assert dose.shape == (B, *dose_engine.dose_grid_shape)


def test_compute_dose_fluence_maps_4d_output_shape(
    dose_engine, default_beam_sequence, default_field_size, default_device, default_dtype, default_ct_image
):
    """compute_dose() with [1, G, H, W] fluence_maps produces correct dose shape."""
    G = len(default_beam_sequence)
    H, W = default_field_size
    fluence_maps = torch.ones(1, G, H, W, device=default_device, dtype=default_dtype)

    dose = dose_engine.compute_dose(
        beam_input=default_beam_sequence,
        density_image=default_ct_image,
        fluence_maps=fluence_maps,
    )

    assert dose.shape == (1, *dose_engine.dose_grid_shape)


def test_compute_dose_fluence_maps_3d_autounsqueeze(
    dose_engine, default_beam_sequence, default_field_size, default_device, default_dtype, default_ct_image
):
    """compute_dose() auto-unsqueezes [G, H, W] fluence_maps to [1, G, H, W]."""
    G = len(default_beam_sequence)
    H, W = default_field_size
    fluence_maps = torch.ones(G, H, W, device=default_device, dtype=default_dtype)

    dose = dose_engine.compute_dose(
        beam_input=default_beam_sequence,
        density_image=default_ct_image,
        fluence_maps=fluence_maps,
    )

    assert dose.shape == (1, *dose_engine.dose_grid_shape)


def test_forward_fluence_maps_multiple_beams_output_shape(
    multi_beam_dose_engine, default_field_size, default_device, default_dtype, default_ct_image
):
    """forward() with multi-beam engine and fluence_maps produces correct dose shape."""
    B = 1
    G = multi_beam_dose_engine.number_of_beams  # 4 beams
    H, W = default_field_size
    fluence_maps = torch.ones(B, G, H, W, device=default_device, dtype=default_dtype)
    mus = torch.ones(B, G, device=default_device, dtype=default_dtype)

    dose = multi_beam_dose_engine.forward(
        leaf_positions=None,
        mus=mus,
        jaw_positions=None,
        density_image=default_ct_image,
        fluence_maps=fluence_maps,
    )

    assert dose.shape == (B, *multi_beam_dose_engine.dose_grid_shape)


# ---------------------------------------------------------------------------
# mus=None tests  (fluence optimisation path — no aperture geometry needed)
# ---------------------------------------------------------------------------

def test_forward_fluence_maps_without_mus_output_shape(
    dose_engine, default_field_size, default_device, default_dtype, default_ct_image
):
    """forward() with fluence_maps and mus=None should run without error and produce correct shape."""
    B, G = 1, dose_engine.number_of_beams
    H, W = default_field_size
    fluence_maps = torch.ones(B, G, H, W, device=default_device, dtype=default_dtype)

    dose = dose_engine.forward(
        leaf_positions=None,
        mus=None,
        jaw_positions=None,
        density_image=default_ct_image,
        fluence_maps=fluence_maps,
    )

    assert dose.shape == (B, *dose_engine.dose_grid_shape)


def test_forward_fluence_maps_mus_scales_dose(
    dose_engine, default_field_size, default_device, default_dtype, default_ct_image
):
    """Providing mus should scale the dose proportionally compared to mus=None."""
    B, G = 1, dose_engine.number_of_beams
    H, W = default_field_size
    fluence_maps = torch.ones(B, G, H, W, device=default_device, dtype=default_dtype)

    dose_no_mus = dose_engine.forward(
        leaf_positions=None,
        mus=None,
        jaw_positions=None,
        density_image=default_ct_image,
        fluence_maps=fluence_maps,
    )

    scale = 3.0
    mus = torch.full((B, G), scale, device=default_device, dtype=default_dtype)
    dose_with_mus = dose_engine.forward(
        leaf_positions=None,
        mus=mus,
        jaw_positions=None,
        density_image=default_ct_image,
        fluence_maps=fluence_maps,
    )

    assert torch.allclose(dose_with_mus, dose_no_mus * scale, atol=1e-5), (
        "dose with mus=scale should equal scale * dose without mus"
    )


def test_forward_fluence_maps_gradient_flow_without_mus(
    dose_engine, default_field_size, default_device, default_dtype
):
    """Gradients should propagate back through fluence_maps even when mus=None."""
    B, G = 1, dose_engine.number_of_beams
    H, W = default_field_size
    fluence_maps = torch.ones(B, G, H, W, device=default_device, dtype=default_dtype, requires_grad=True)
    # Use uniform non-zero density so pencil-beam kernels are non-trivial
    water_ct = torch.ones((B, *dose_engine.dose_grid_shape), device=default_device, dtype=default_dtype)

    dose = dose_engine.forward(
        leaf_positions=None,
        mus=None,
        jaw_positions=None,
        density_image=water_ct,
        fluence_maps=fluence_maps,
    )
    dose.sum().backward()

    assert fluence_maps.grad is not None, "Gradients should reach fluence_maps even without mus"
    assert torch.any(fluence_maps.grad != 0), "At least some fluence_maps gradients should be non-zero"


# ---------------------------------------------------------------------------
# Equivalence test
# ---------------------------------------------------------------------------

def test_fluence_maps_equivalent_to_aperture_path(
    dose_engine, default_beam_sequence, default_ct_image
):
    """Dose from pre-computed fluence_maps must equal dose from aperture parameters."""
    leaf_positions = default_beam_sequence.leaf_positions.unsqueeze(0)
    mus = default_beam_sequence.mus.unsqueeze(0)
    jaw_positions = default_beam_sequence.jaw_positions.unsqueeze(0)

    # Standard aperture-based run; capture the intermediate fluence maps [B*G, H, W]
    _, batched_fluence_maps, _, dose_aperture = dose_engine.forward(
        leaf_positions=leaf_positions,
        mus=mus,
        jaw_positions=jaw_positions,
        density_image=default_ct_image,
        return_intermediates=True,
    )

    # Re-run with the extracted maps and the same mus — both paths now scale by mus
    dose_from_maps = dose_engine.forward(
        leaf_positions=None,
        mus=mus,
        jaw_positions=None,
        density_image=default_ct_image,
        fluence_maps=batched_fluence_maps.detach(),
    )

    assert torch.allclose(dose_aperture, dose_from_maps, atol=1e-5), (
        "Dose from fluence_maps path should match dose from aperture path"
    )


# ---------------------------------------------------------------------------
# Gradient flow test (with mus)
# ---------------------------------------------------------------------------

def test_forward_fluence_maps_gradient_flow(
    dose_engine, default_field_size, default_device, default_dtype
):
    """Gradients should propagate back through fluence_maps into the loss."""
    B, G = 1, dose_engine.number_of_beams
    H, W = default_field_size
    fluence_maps = torch.ones(B, G, H, W, device=default_device, dtype=default_dtype, requires_grad=True)
    mus = torch.ones(B, G, device=default_device, dtype=default_dtype)
    # Use uniform non-zero density so pencil-beam kernels are non-trivial
    water_ct = torch.ones((B, *dose_engine.dose_grid_shape), device=default_device, dtype=default_dtype)

    dose = dose_engine.forward(
        leaf_positions=None,
        mus=mus,
        jaw_positions=None,
        density_image=water_ct,
        fluence_maps=fluence_maps,
    )
    dose.sum().backward()

    assert fluence_maps.grad is not None, "Gradients should reach fluence_maps"
    assert torch.any(fluence_maps.grad != 0), "At least some fluence_maps gradients should be non-zero"


# ---------------------------------------------------------------------------
# Validation / error tests
# ---------------------------------------------------------------------------

def test_forward_fluence_maps_wrong_spatial_dims_raises(
    dose_engine, default_device, default_dtype, default_ct_image
):
    """forward() with fluence_maps whose spatial dims don't match field_size should raise."""
    B, G = 1, dose_engine.number_of_beams
    bad_maps = torch.ones(B, G, 100, 100, device=default_device, dtype=default_dtype)

    with pytest.raises(ShapeError, match="shape mismatch"):
        dose_engine.forward(
            leaf_positions=None,
            mus=None,
            jaw_positions=None,
            density_image=default_ct_image,
            fluence_maps=bad_maps,
        )


def test_forward_fluence_maps_wrong_ndim_raises(
    dose_engine, default_field_size, default_device, default_dtype, default_ct_image
):
    """forward() with a 2D fluence_maps tensor should raise ValueError."""
    bad_maps = torch.ones(*default_field_size, device=default_device, dtype=default_dtype)  # 2D

    with pytest.raises(ValueError):
        dose_engine.forward(
            leaf_positions=None,
            mus=None,
            jaw_positions=None,
            density_image=default_ct_image,
            fluence_maps=bad_maps,
        )


def test_engine_errors_are_typed_and_explain_the_fix(default_machine_config, default_resolution,
                                                     default_ct_array_shape, default_beam_sequence,
                                                     default_kernel_size, default_device, default_dtype):
    """Shape, device and state problems raise PyDoseRT types rather than bare
    Exception or a stripped-away assert, and say what to do about it."""
    from pydosert.exceptions import DeviceDtypeError, EngineStateError, PyDoseRTError

    engine = DoseEngine(machine_config=default_machine_config, kernel_size=default_kernel_size,
                        dose_grid_spacing=default_resolution, dose_grid_shape=default_ct_array_shape,
                        beam_template=default_beam_sequence, device=default_device, dtype=default_dtype)
    ct = torch.ones((1, *default_ct_array_shape), device=default_device, dtype=default_dtype)
    sequence = default_beam_sequence

    with pytest.raises(ShapeError, match="CT shape mismatch"):
        engine.compute_dose(sequence, density_image=ct[:, :-1])

    if default_device.type == "cuda":        # a mixed-device call names both devices
        with pytest.raises(DeviceDtypeError, match="Input is on cpu but the engine was built on cuda"):
            engine.compute_dose(sequence, density_image=ct.cpu())

    with pytest.raises(DeviceDtypeError, match="dtype"):   # and a mixed-dtype one names both dtypes
        engine.compute_dose(sequence, density_image=ct.double())

    bare = DoseEngine(machine_config=default_machine_config, kernel_size=default_kernel_size,
                      dose_grid_spacing=default_resolution, dose_grid_shape=default_ct_array_shape,
                      device=default_device, dtype=default_dtype)
    with pytest.raises(EngineStateError, match="beam template"):
        bare.forward(leaf_positions=sequence.leaf_positions.unsqueeze(0), mus=sequence.mus.unsqueeze(0),
                     jaw_positions=sequence.jaw_positions.unsqueeze(0), density_image=ct)

    assert issubclass(ShapeError, PyDoseRTError) and issubclass(ShapeError, ValueError)


def test_beam_sequence_is_immutable_but_stays_differentiable(default_beam_sequence):
    """Beam and BeamSequence are frozen: rebinding a field raises instead of
    silently doing nothing, while autograd and the derive-a-copy API keep working."""
    from dataclasses import FrozenInstanceError, replace

    sequence = default_beam_sequence

    with pytest.raises(FrozenInstanceError):
        sequence.iso_center = (1.0, 2.0, 3.0)
    with pytest.raises(FrozenInstanceError):
        sequence.mus = torch.ones_like(sequence.mus)
    # seq[0] returns views into the sequence, so a rebind there would have been a
    # silent no-op rather than an edit of the sequence; frozen turns it into an error.
    with pytest.raises(FrozenInstanceError):
        sequence[0].mu = torch.zeros(())

    shifted = replace(sequence, iso_center=(1.0, 2.0, 3.0))
    assert shifted.iso_center == (1.0, 2.0, 3.0)
    assert sequence.iso_center != (1.0, 2.0, 3.0)      # original untouched
    assert shifted.mus is sequence.mus                 # tensors shared, not copied

    assert sequence.mus.requires_grad
    sequence.mus.sum().backward()
    assert sequence.mus.grad is not None


def test_calibrate_runs_and_sets_the_energy_scale(default_machine_config, default_resolution,
                                                  default_ct_array_shape, default_kernel_size,
                                                  default_device, default_dtype):
    """calibrate() builds its own water phantom beam and solves for the energy scale."""
    engine = DoseEngine(machine_config=default_machine_config, kernel_size=default_kernel_size,
                        dose_grid_spacing=default_resolution, dose_grid_shape=default_ct_array_shape,
                        device=default_device, dtype=default_dtype)
    engine.calibrate(verbose=False)
    assert engine.machine_config.mean_photon_energy_MeV > 0
    assert not engine.layers_initialized


# ---------------------------------------------------------------------------
# X jaws (along leaf travel)
# ---------------------------------------------------------------------------

def _leaky_arc(default_device, default_dtype, x_jaws=None):
    """Four beams, every leaf pair open 30 mm at the centre, Y jaws open, collimator 0 and 30 deg."""
    seq = BeamSequence.create(
        gantry_angles_deg=[0.0, 90.0, 180.0, 270.0],
        collimator_angles_deg=[0.0, 30.0, 0.0, 30.0],
        number_of_leaf_pairs=10,
        field_size=(400, 400),
        iso_center=(96.0, 96.0, 96.0),
        open_field_size=30.0,
        device=default_device,
        dtype=default_dtype,
        requires_grad=False,
    )
    jaws = torch.tensor([-60.0, 60.0], device=default_device, dtype=default_dtype).expand(4, 2).clone()
    return replace(seq, jaw_positions=jaws, x_jaw_positions=x_jaws)


@pytest.fixture
def leaky_engine(default_resolution, default_ct_array_shape, default_kernel_size, default_device, default_dtype):
    config = MachineConfig(preset="test", head_scatter_amplitude=None, head_scatter_sigma=None,
                           penumbra_fwhm=[3.0, 3.0], profile_corrections=None, mlc_transmission=0.05)
    return DoseEngine(machine_config=config, kernel_size=default_kernel_size,
                      dose_grid_spacing=default_resolution, dose_grid_shape=default_ct_array_shape,
                      beam_template=_leaky_arc(default_device, default_dtype),
                      device=default_device, dtype=default_dtype)


def test_x_jaws_none_or_wide_open_leave_the_dose_unchanged(leaky_engine, default_ct_array_shape,
                                                          default_device, default_dtype):
    water = torch.ones((1, *default_ct_array_shape), device=default_device, dtype=default_dtype)
    wide = torch.tensor([-300.0, 300.0], device=default_device, dtype=default_dtype).expand(4, 2).clone()
    before = leaky_engine.compute_dose(_leaky_arc(default_device, default_dtype), density_image=water)
    assert torch.equal(leaky_engine.compute_dose(_leaky_arc(default_device, default_dtype, wide),
                                                 density_image=water), before)


def test_x_jaws_cut_the_leakage_outside_and_keep_the_field(leaky_engine, default_ct_array_shape,
                                                         default_resolution, default_device, default_dtype):
    water = torch.ones((1, *default_ct_array_shape), device=default_device, dtype=default_dtype)
    x_jaws = torch.tensor([-25.0, 25.0], device=default_device, dtype=default_dtype).expand(4, 2).clone()
    without = leaky_engine.compute_dose(_leaky_arc(default_device, default_dtype), density_image=water)[0]
    with_x = leaky_engine.compute_dose(_leaky_arc(default_device, default_dtype, x_jaws), density_image=water)[0]

    # inside the Y jaws (+-60 mm along H, the rotation axis), by distance from the isocentre in (D, W)
    without, with_x = without[22:42], with_x[22:42]
    d = torch.arange(default_ct_array_shape[1], device=default_device) * default_resolution[1] - 96.0
    w = torch.arange(default_ct_array_shape[2], device=default_device) * default_resolution[2] - 96.0
    r = torch.sqrt(d[:, None] ** 2 + w[None, :] ** 2)
    centre, far = r < 5.0, r > 60.0
    assert torch.allclose(with_x[:, centre], without[:, centre], rtol=0.01)   # the 30 mm field stays
    assert float(with_x[:, far].sum()) < 0.8 * float(without[:, far].sum())   # the leakage is cut


def test_x_jaws_through_forward_and_chunks_agree(leaky_engine, default_ct_array_shape, default_device, default_dtype):
    water = torch.ones((1, *default_ct_array_shape), device=default_device, dtype=default_dtype)
    x_jaws = torch.tensor([[-25.0, 25.0], [-10.0, 40.0], [-30.0, 5.0], [-20.0, 20.0]],
                          device=default_device, dtype=default_dtype)
    seq = _leaky_arc(default_device, default_dtype, x_jaws)
    full = leaky_engine.compute_dose(seq, density_image=water)
    chunked = leaky_engine.compute_dose(seq, density_image=water, beam_chunk_size=1)
    direct = leaky_engine.forward(seq.leaf_positions[None], seq.mus[None], seq.jaw_positions[None], water,
                                  x_jaw_positions=x_jaws[None])
    assert torch.allclose(chunked, full, rtol=1e-5, atol=1e-6 * float(full.max()))
    assert torch.equal(direct, full)
    with pytest.raises(ShapeError, match="X jaw"):
        leaky_engine.forward(seq.leaf_positions[None], seq.mus[None], seq.jaw_positions[None], water,
                             x_jaw_positions=x_jaws)
