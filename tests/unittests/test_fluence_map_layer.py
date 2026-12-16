from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent.absolute()))
import pytest
import numpy as np
import torch
from pydosert.data import MachineConfig
from pydosert.layers import FluenceMapLayer
from pydosert.physics.fluence.fluence_modeling import fit_profile_params, profile_map_from_params
from pydosert.utils.grad_monitor import GradMonitor
from pydosert.utils.utils import get_shapes
 
@pytest.fixture
def fluence_map_layer(default_machine_config, default_resolution, default_field_size, default_device, default_dtype):
    """Fixture to create a FluenceMapLayer instance"""
    return FluenceMapLayer(
        default_machine_config,
        field_size=default_field_size,
        device=default_device,
        dtype=default_dtype
    )

@pytest.mark.parametrize(
    "center, width",
    [
        (-0.7, 0.05),
        (0.7, 0.05),
    ]
)
def test_fluence_map_leaves_center_per_width(fluence_map_layer, default_machine_config, default_number_of_beams, default_field_size, default_dtype, default_device, center, width):
    """Test that fluence map behaves correctly based on input width."""
    shapes = get_shapes(default_machine_config, 
                        number_of_beams=default_number_of_beams, 
                        field_size=default_field_size)
    y_mlc = torch.zeros(shapes["MLCs"], dtype=default_dtype, device=default_device)
    expected = (center * default_field_size[0] / 2) + default_field_size[0] / 2
    y_mlc[:, :, :, 0] = (center * default_field_size[0] / 2) - (width * default_field_size[0] / 2)  # Set left positions
    y_mlc[:, :, :, 1] = (center * default_field_size[0] / 2) + (width * default_field_size[0] / 2)  # Set right positions
    y_mlc = y_mlc.clone().detach().requires_grad_(True)
    y_jaws = torch.zeros(shapes["jaws"], dtype=default_dtype, device=default_device)
    y_jaws[:, :, 0] = - default_field_size[1] / 2
    y_jaws[:, :, 1] = default_field_size[1] / 2
    y_jaws = y_jaws.clone().detach().requires_grad_(True)

    fluence_map = fluence_map_layer(y_mlc, y_jaws)

    # Convert TensorFlow tensor to numpy if necessary
    if isinstance(fluence_map, torch.Tensor):
        fluence_map = fluence_map.cpu().detach().numpy()

    print(f"Test Case - Center: {center}, Width: {width}")
    print("Fluence Map Shape:", fluence_map.shape)
    actual = np.mean(np.argwhere(fluence_map > 0.5), (0))[2] # Look for the center of the one values

    assert actual == pytest.approx(expected, 0.01)

@pytest.mark.parametrize(
    "center, width",
    [
        (0.0, 0.0),
        (0.0, 0.001),
        (0.0, 0.5),
        (0.0, 1.0),
    ]
)
def test_fluence_map_leaves_open_per_width(fluence_map_layer, default_machine_config, default_number_of_beams, default_field_size, default_dtype, default_device, center, width):
    """Test that fluence map behaves correctly based on input width."""
    shapes = get_shapes(default_machine_config, 
                        number_of_beams=default_number_of_beams, 
                        field_size=default_field_size)
    y_mlc = torch.zeros(shapes["MLCs"], dtype=default_dtype, device=default_device)
    y_mlc[:, :, :, 0] = (center * default_field_size[0] / 2) - (width * default_field_size[0] / 2)  # Set left positions
    y_mlc[:, :, :, 1] = (center * default_field_size[0] / 2) + (width * default_field_size[0] / 2)  # Set right positions
    y_mlc = y_mlc.clone().detach().requires_grad_(True)
    y_jaws = torch.zeros(shapes["jaws"], dtype=default_dtype, device=default_device)
    y_jaws[:, :, 0] = - default_field_size[1] / 2
    y_jaws[:, :, 1] = default_field_size[1] / 2
    y_jaws = y_jaws.clone().detach().requires_grad_(True)

    fluence_map = fluence_map_layer(y_mlc, y_jaws)

    # Convert TensorFlow tensor to numpy if necessary
    if isinstance(fluence_map, torch.Tensor):
        fluence_map = fluence_map.cpu().detach().numpy()

    print(f"Test Case - Center: {center}, Width: {width}")
    print("Fluence Map Shape:", fluence_map.shape)

    ones = np.mean(fluence_map)  # Count pixels that are effectively one

    assert ones == pytest.approx(width, abs=0.01)

@pytest.mark.parametrize(
    "center, width",
    [
        (0.0, 0.0),
        (0.0, 0.5),
        (0.0, 1.0),
    ]
)
def test_fluence_map_jaws_open_per_width(fluence_map_layer, default_machine_config, default_number_of_beams, default_dtype, default_device, default_field_size, center, width):
    """Test that fluence map behaves correctly based on input width."""
    shapes = get_shapes(default_machine_config, 
                        number_of_beams=default_number_of_beams, 
                        field_size=default_field_size)
    y_mlc = torch.zeros(shapes["MLCs"], dtype=default_dtype, device=default_device)
    y_mlc[:, :, :, 0] = - default_field_size[0] / 2
    y_mlc[:, :, :, 1] = default_field_size[0] / 2
    y_mlc = y_mlc.clone().detach().requires_grad_(True)
    y_jaws = torch.zeros(shapes["jaws"], dtype=default_dtype, device=default_device)
    y_jaws[:, :, 0] = (center * default_field_size[1] / 2) - (width * default_field_size[1] / 2)  # Set bottom positions
    y_jaws[:, :, 1] = (center * default_field_size[1] / 2) + (width * default_field_size[1] / 2)  # Set top positions
    y_jaws = y_jaws.clone().detach().requires_grad_(True)

    fluence_map = fluence_map_layer(y_mlc, y_jaws)

    # Convert TensorFlow tensor to numpy if necessary
    if isinstance(fluence_map, torch.Tensor):
        fluence_map = fluence_map.cpu().detach().numpy()

    print(f"Test Case - Center: {center}, Width: {width}")
    print("Fluence Map Shape:", fluence_map.shape)

    ones = np.mean(fluence_map)  # Count pixels that are effectively one

    assert ones == pytest.approx(width, abs=0.01)

def test_fluence_map_output_shape(fluence_map_layer, default_machine_config, default_number_of_beams, default_dtype, default_device, default_field_size):
    """Test that fluence map behaves correctly based on input width."""
    shapes = get_shapes(default_machine_config, 
                        number_of_beams=default_number_of_beams, 
                        field_size=default_field_size)
    y_mlc = torch.zeros(shapes["MLCs"], dtype=default_dtype, device=default_device)
    expected = shapes["fluence_maps"]

    fluence_map = fluence_map_layer(y_mlc)

    assert fluence_map.shape == expected, f"Expected shape {expected}, but got {fluence_map.shape}"

def test_fluence_map_leaves_gradients_closing(fluence_map_layer, default_machine_config, default_number_of_beams, default_field_size, default_dtype, default_device):
    """Test that fluence map behaves correctly based on input width."""
    shapes = get_shapes(default_machine_config, 
                        number_of_beams=default_number_of_beams, 
                        field_size=default_field_size)
    y_mlc = torch.zeros(shapes["MLCs"], dtype=default_dtype, device=default_device)
    y_mlc[..., 0] = 0.0
    y_mlc[..., 1] = 1.0
    y_mlc = torch.nn.Parameter(y_mlc, requires_grad=True)

    monitor = GradMonitor(modules_to_watch=[""]).install(fluence_map_layer)
    fluence_map = fluence_map_layer(y_mlc)
    loss = torch.mean(torch.abs(torch.zeros_like(fluence_map).detach() - fluence_map))
    optimizer = torch.optim.Adam([y_mlc], lr=1e-2)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    _, _, grad_max = np.array([float(x) for x in monitor.summary().split('(')[-1].split(')')[0].split(',')])

    assert grad_max > 0.0, "Gradients don't close fluence map"

def test_fluence_map_leaves_gradients_opening(fluence_map_layer, default_machine_config, default_number_of_beams, default_field_size, default_dtype, default_device):
    """Test that fluence map behaves correctly based on input width."""
    shapes = get_shapes(default_machine_config, 
                        number_of_beams=default_number_of_beams, 
                        field_size=default_field_size)
    y_mlc = torch.zeros(shapes["MLCs"], dtype=default_dtype, device=default_device)
    y_mlc[..., 0] = 0.5 # Set left positions
    y_mlc[..., 1] = 0.5 # Set right positions
    y_mlc = torch.nn.Parameter(y_mlc, requires_grad=True)

    monitor = GradMonitor(modules_to_watch=[""]).install(fluence_map_layer)
    fluence_map = fluence_map_layer(y_mlc)
    loss = torch.mean(torch.abs(torch.ones_like(fluence_map).detach() - fluence_map))
    optimizer = torch.optim.Adam([y_mlc], lr=1e-2)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    grad_min, _, _ = np.array([float(x) for x in monitor.summary().split('(')[-1].split(')')[0].split(',')])

    assert grad_min < 0.0, "Gradients don't open fluence map"


def _closed_leaves_and_jaws(machine_config, field_size, device, dtype, gap_mm=0.0):
    """One beam: every leaf pair closed to `gap_mm` at the centre, jaws across the rows wide open."""
    shapes = get_shapes(machine_config, number_of_beams=1, field_size=field_size)
    y_mlc = torch.zeros(shapes["MLCs"], dtype=dtype, device=device)
    y_mlc[..., 0] = -gap_mm / 2
    y_mlc[..., 1] = gap_mm / 2
    y_jaws = torch.zeros(shapes["jaws"], dtype=dtype, device=device)
    y_jaws[..., 0] = -field_size[0] / 2
    y_jaws[..., 1] = field_size[0] / 2
    return y_mlc, y_jaws


@pytest.mark.parametrize("penumbra_fwhm", [None, [3.0, 5.0]])
def test_x_jaws_none_or_wide_open_change_nothing(default_field_size, default_device, default_dtype, penumbra_fwhm):
    """x_jaw_positions=None is the old call, and X jaws beyond the field give the same map bit for bit."""
    config = MachineConfig(preset="test", head_scatter_amplitude=None, head_scatter_sigma=None,
                           penumbra_fwhm=penumbra_fwhm, profile_corrections=None, mlc_transmission=0.02)
    layer = FluenceMapLayer(config, field_size=default_field_size, device=default_device, dtype=default_dtype)
    y_mlc, y_jaws = _closed_leaves_and_jaws(config, default_field_size, default_device, default_dtype, gap_mm=60.0)
    wide = torch.tensor([[[-300.0, 300.0]]], dtype=default_dtype, device=default_device)

    before = layer(y_mlc, y_jaws)
    assert torch.equal(layer(y_mlc, y_jaws, None), before)
    assert torch.equal(layer(y_mlc, y_jaws, wide), before)
    assert torch.equal(layer(y_mlc, None, wide), layer(y_mlc))


def test_x_jaws_block_closed_leaf_leakage_outside_their_opening(default_field_size, default_device, default_dtype):
    """Closed leaves leak their transmission only inside the X-jaw opening; outside it the jaws block (0)."""
    transmission = 0.02
    config = MachineConfig(preset="test", head_scatter_amplitude=None, head_scatter_sigma=None,
                           penumbra_fwhm=None, profile_corrections=None, mlc_transmission=transmission)
    layer = FluenceMapLayer(config, field_size=default_field_size, device=default_device, dtype=default_dtype)
    y_mlc, y_jaws = _closed_leaves_and_jaws(config, default_field_size, default_device, default_dtype, gap_mm=40.0)
    x_jaws = torch.tensor([[[-50.0, 50.0]]], dtype=default_dtype, device=default_device)

    without = layer(y_mlc, y_jaws)[0]       # [H, W], leaves travel along W
    with_x = layer(y_mlc, y_jaws, x_jaws)[0]
    x_mm = (torch.arange(default_field_size[1], device=default_device) + 0.5) - default_field_size[1] / 2

    inside = x_mm.abs() < 49.0
    outside = x_mm.abs() > 51.0
    assert torch.equal(with_x[:, inside], without[:, inside])            # leaves' opening and leakage untouched
    assert torch.all(with_x[:, outside] == 0.0)                         # blocked like outside the other jaws
    assert torch.allclose(without[:, outside], torch.full_like(without[:, outside], transmission))  # leaked before
    assert float(with_x[:, (x_mm.abs() > 25.0) & inside].mean()) == pytest.approx(transmission)


def test_x_jaws_have_gradients(default_field_size, default_device, default_dtype):
    config = MachineConfig(preset="test", head_scatter_amplitude=None, head_scatter_sigma=None,
                           penumbra_fwhm=None, profile_corrections=None)
    layer = FluenceMapLayer(config, field_size=default_field_size, device=default_device, dtype=default_dtype)
    y_mlc, y_jaws = _closed_leaves_and_jaws(config, default_field_size, default_device, default_dtype, gap_mm=100.0)
    x_jaws = torch.tensor([[[-20.3, 20.6]]], dtype=default_dtype, device=default_device, requires_grad=True)
    layer(y_mlc, y_jaws, x_jaws).sum().backward()
    assert x_jaws.grad[0, 0, 0] < 0 and x_jaws.grad[0, 0, 1] > 0      # opening the jaws adds fluence


@pytest.mark.parametrize("x_jaws", [False, True])
def test_jaw_defined_fields_get_their_output_factors(default_device, default_dtype, x_jaws):
    """A 5x5 and a 20x20 cm field read the output-factor table at 50 and 200 mm.

    The field is shaped by the jaws across the rows and, along leaf travel, by the X jaws
    (leaves retracted) or by the leaves.
    """
    config = MachineConfig(preset="varian_10MV", head_scatter_amplitude=None, head_scatter_sigma=None,
                           penumbra_fwhm=None, profile_corrections=None)
    sizes, factors = config.output_factors
    layer = FluenceMapLayer(config, field_size=(400, 400), device=default_device, dtype=default_dtype)
    centre = {}
    for side in (50.0, 200.0):
        leaves = torch.zeros(1, 1, config.number_of_leaf_pairs, 2, device=default_device, dtype=default_dtype)
        leaf_half = 195.0 if x_jaws else side / 2
        leaves[..., 0], leaves[..., 1] = -leaf_half, leaf_half
        jaws = torch.tensor([[[-side / 2, side / 2]]], device=default_device, dtype=default_dtype)
        x = jaws.clone() if x_jaws else None
        centre[side] = float(layer(leaves, jaws, x)[0, 200, 200])
    assert centre[50.0] == pytest.approx(factors[sizes.index(50.0)], rel=1e-5)
    assert centre[200.0] == pytest.approx(factors[sizes.index(200.0)], rel=1e-5)


# --------------------------------------------------------------------------- off-axis profile

PROFILE = [0.2338, 142.55, -0.047]        # varian_10MV's table, fitted


def _profile(r_mm, p=PROFILE):
    import math
    return 1.0 + p[0] * (1.0 - math.exp(-(r_mm / p[1]) ** 2)) + p[2] * (r_mm / 100.0) ** 2


def test_profile_map_is_one_on_axis_and_even_in_radius():
    """f(0) = 1 whatever the parameters, so the reference point calibrate() uses is untouched."""
    m = profile_map_from_params(PROFILE, (400, 400), 1.0)
    assert float(m[200, 200]) == pytest.approx(1.0, abs=1e-6)
    for r in (50, 100, 150):
        assert float(m[200, 200 + r]) == pytest.approx(_profile(r), rel=1e-5)
        assert float(m[200, 200 - r]) == pytest.approx(float(m[200 + r, 200]), rel=1e-6)
    assert float(profile_map_from_params([0.0, 50.0, 0.0], (8, 8), 1.0).min()) == 1.0


def test_profile_map_is_clamped_at_zero():
    """A steep negative B would otherwise take the fluence below zero far off axis."""
    m = profile_map_from_params([0.0, 50.0, -10.0], (400, 400), 1.0)
    assert float(m.min()) == 0.0


@pytest.mark.parametrize("from_coefficients", [True, False])
def test_field_radius_clips_the_profile_map(default_device, default_dtype, from_coefficients):
    """The primary-collimator cone zeroes the correction beyond its radius, table or polynomial."""
    extra = ({"profile_params": PROFILE} if from_coefficients
             else {"profile_params": None,
                   "profile_corrections": [[0.0, 100.0, 200.0], [1.0, 1.04, 1.03]]})
    config = MachineConfig(preset="varian_10MV", field_radius_mm=150.0, **extra)
    layer = FluenceMapLayer(config, field_size=(400, 400), device=default_device, dtype=default_dtype)
    m = layer.profile_correction_map[0, 0]
    assert float(m[200, 200 + 140]) > 0.9
    assert float(m[200, 200 + 160]) == 0.0


def test_fit_profile_params_recovers_them_and_ignores_the_cone_taper():
    """The taper to zero at the cone belongs to field_radius_mm, not to the horns."""
    radii = [0.0, 25.0, 50.0, 75.0, 100.0, 125.0, 150.0, 175.0, 200.0, 220.0, 240.0]
    values = [_profile(r) for r in radii[:-2]] + [0.6, 0.0]
    assert fit_profile_params(radii, values) == pytest.approx(PROFILE, rel=1e-3)


def test_profile_params_reach_the_fluence(default_device, default_dtype):
    """The layer applies f(r) to the primary, at the radius of each pixel."""
    config = MachineConfig(preset="varian_10MV", head_scatter_amplitude=None, head_scatter_sigma=None,
                           penumbra_fwhm=None, output_factors=None, profile_corrections=None,
                           profile_params=PROFILE)
    layer = FluenceMapLayer(config, field_size=(400, 400), device=default_device, dtype=default_dtype)
    leaves = torch.zeros(1, 1, config.number_of_leaf_pairs, 2, device=default_device, dtype=default_dtype)
    leaves[..., 0], leaves[..., 1] = -195.0, 195.0
    jaws = torch.tensor([[[-195.0, 195.0]]], device=default_device, dtype=default_dtype)
    fluence = layer(leaves, jaws)[0]
    assert float(fluence[200, 200]) == pytest.approx(1.0, rel=1e-4)
    assert float(fluence[200, 300]) == pytest.approx(_profile(100.0), rel=1e-3)


@pytest.mark.parametrize("kwargs", [
    {"profile_corrections": [[0.0, 100.0], [1.0, 1.04]], "profile_params": PROFILE},   # both set
    {"profile_params": [0.05, 90.0]},                                                  # two values, not three
    {"profile_params": [0.05, 0.0, -0.01]},                                            # sigma must be positive
    {"field_radius_mm": 0.0},
])
def test_machine_config_takes_one_valid_profile_model(kwargs):
    with pytest.raises(ValueError, match="profile_params|profile_corrections|sigma_mm|field_radius_mm"):
        MachineConfig(preset="varian_10MV", **kwargs)
