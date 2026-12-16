"""The contamination term raises the build-up only, and only when the machine has it."""

import pytest
import torch

from pydosert import DoseEngine
from pydosert.data import BeamSequence, MachineConfig


def _water_cax(contamination, device):
    cfg = MachineConfig(preset="varian_10MV")
    cfg.electron_contamination = contamination
    shape, res = (80, 90, 80), (2.0, 2.0, 2.0)
    iso = (80.0, 101.0, 80.0)                       # water from voxel 1, 10 cm deep
    water = torch.zeros(1, *shape, device=device)
    water[:, :, 1:, :] = 1.0
    seq = BeamSequence.create([0.0], cfg.number_of_leaf_pairs, (400, 400), iso,
                              open_field_size=100.0, device=device, dtype=torch.float32,
                              requires_grad=False)
    engine = DoseEngine(machine_config=cfg, kernel_size=25, dose_grid_spacing=res,
                        dose_grid_shape=shape, beam_template=seq, device=device,
                        dtype=torch.float32)
    engine.calibrate(verbose=False)
    with torch.no_grad():
        return engine.compute_dose(seq, density_image=water)[0][40, :, 40]


def test_contamination_raises_the_build_up_and_not_the_reference_depth(default_device):
    off = _water_cax(None, default_device)
    on = _water_cax([1.2, 60.0, 9.5], default_device)
    assert float(on[1] / off[1]) > 1.05                             # 1 mm deep
    assert float(on[51] / off[51]) == pytest.approx(1.0, abs=1e-4)  # 10 cm, the calibration depth


def test_only_commissioned_presets_carry_contamination():
    """The two clinical configs carry their own fitted contamination; the rest none."""
    from pydosert.data.machine_config import list_machine_presets
    for name in list_machine_presets():
        expected = {"elekta_10MV": [1.0326, 47.16, 10.46],
                    "varian_10MV": [1.2, 60.0, 16.0]}.get(name)
        assert MachineConfig(preset=name).electron_contamination == expected


def test_pencil_depth_contamination_is_zero_in_air_and_unchanged_inside(default_device, monkeypatch):
    """PencilDepthEngine gates contamination by each BEV voxel's own density: the air in
    front of the skin receives none, and inside the patient the gate changes nothing."""
    from pydosert import PencilDepthEngine
    from pydosert.layers.PencilDepthLayer import PencilDepthLayer
    from test_half_precision import _ct, _engine, _sequence

    ct = _ct(default_device)
    inside = ct[0] > 0

    def dose(contamination: bool = True):
        engine = _engine(PencilDepthEngine, default_device)
        if not contamination:
            engine.machine_config.electron_contamination = None
        with torch.no_grad():
            return engine.compute_dose(_sequence(default_device), ct, beam_chunk_size=2)[0]

    with_ec, without_ec = dose(True), dose(False)
    monkeypatch.setattr(PencilDepthLayer, "TISSUE_DENSITY", -1.0)   # every voxel tissue
    ungated = dose(True)
    m = float(with_ec.abs().max())
    assert float((with_ec - without_ec)[~inside].abs().max()) / m < 1e-6     # none in air
    assert float((with_ec - without_ec)[inside].max()) / m > 1e-2            # build-up raised
    assert float((with_ec - ungated)[inside].abs().max()) / m < 1e-6         # inside unchanged
    assert float((ungated - without_ec)[~inside].abs().max()) / m > 1e-3     # gate mattered
