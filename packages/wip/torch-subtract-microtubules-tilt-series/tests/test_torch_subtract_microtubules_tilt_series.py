import pytest
import torch
from torch_subtract_membranes_tilt_series import (
    project_voxels,
    voxel_projection_matrices,
)
from torch_tilt_series import TiltSeries

from torch_subtract_microtubules_tilt_series import (
    MicrotubuleModel,
    microtubule_geometry,
    model_microtubules,
    subtract_microtubules,
    trace_microtubules,
)

PIXEL_SPACING = 10.0
SHAPE = (48, 96, 96)


def _axis(z0=24.0, y0=40.0, bend=6.0):
    """A gently bent axis along x, one point per voxel of arc length."""
    x = torch.arange(4, 92).float()
    u = (x - 48) / 44
    return torch.stack([z0 + 4 * u, y0 + bend * u**2, x], dim=-1)


def _distance(axis):
    zyx = torch.cartesian_prod(*[torch.arange(n).float() for n in SHAPE])
    return torch.cdist(zyx, axis).amin(-1).view(SHAPE)


def _wall(distance):
    """A 250 A wide tube with a 40 A thick wall."""
    return torch.exp(-0.5 * ((distance - 10.5) / 1.5) ** 2)


def _lattice_wall(axis, repeat=4.2, hand=-1):
    """The same tube, modulated by a 13-protofilament, 3-start lattice."""
    g = microtubule_geometry([axis], SHAPE, radius=16)
    phi = torch.atan2(g.radial[:, 1], g.radial[:, 0])
    s = 2 * torch.pi * g.arc_length / repeat
    modulation = (
        1
        + 0.8 * torch.cos(13 * phi)
        + 0.8 * torch.cos(s + hand * 3 * phi + 0.4)
        + 0.8 * torch.cos(s - hand * 10 * phi - 1.0)
    )
    volume = torch.zeros(SHAPE)
    volume[g.voxels.long().unbind(-1)] = modulation * _wall(g.radial.norm(dim=-1))
    return volume


def _tilt_series(n_tilts=9):
    return TiltSeries(
        tilt_angles=torch.linspace(-48, 48, n_tilts),
        tilt_axis_angle=torch.full((n_tilts,), 85.0),
        sample_translations=torch.zeros(n_tilts, 2),
    )


def _project_volume(tilt_series, volume):
    voxels = torch.nonzero(volume.abs() > 1e-4)
    matrices = voxel_projection_matrices(tilt_series, SHAPE, PIXEL_SPACING)
    values = volume[tuple(voxels.T)]
    return project_voxels(values, voxels, matrices, SHAPE[1:])


@pytest.mark.parametrize("y_second", [None, 70.0])
def test_trace_follows_axes(y_second):
    axes = [_axis()] + ([] if y_second is None else [_axis(y0=y_second)])
    probabilities = sum((_distance(a) < 12.5).float() for a in axes).clamp(max=1)
    traces = trace_microtubules(probabilities, PIXEL_SPACING)
    assert len(traces) == len(axes)
    for axis in axes:
        errors = [torch.cdist(t, axis).amin(-1) for t in traces]
        best = min(errors, key=lambda e: e.mean())
        assert best.mean() < 1
        assert len(best) > 70  # most of the 88 voxels
    steps = traces[0].diff(dim=0).norm(dim=-1)
    torch.testing.assert_close(steps, torch.ones_like(steps), atol=0.02, rtol=0)


def test_geometry_is_cylindrical():
    axis = _axis()
    g = microtubule_geometry([axis, _axis(y0=62.0)], SHAPE, radius=16)
    assert g.n_microtubules == 2
    first = g.slice_label[g.slice_index] == 0
    voxels, radial = g.voxels[first].long(), g.radial[first]
    assert len(voxels.unique(dim=0)) == len(voxels)
    # away from the ends: every voxel is there, at the right distance
    middle = (voxels[:, 2] >= 20) & (voxels[:, 2] < 76)
    distance = _distance(axis)
    assert middle.sum() == (distance[:, :, 20:76] <= 16).sum()
    true = distance[voxels[middle].unbind(-1)]
    torch.testing.assert_close(radial[middle].norm(dim=-1), true, atol=0.1, rtol=0)
    # frames are orthonormal and normal to the axis
    identity = torch.eye(2).expand(len(g.frame), 2, 2)
    torch.testing.assert_close(g.frame @ g.frame.mT, identity, atol=1e-5, rtol=0)


@pytest.mark.parametrize("shared_profile", [True, False])
def test_profile_from_volume(shared_profile):
    axes = [_axis(y0=30.0), _axis(y0=66.0)]
    volume = sum(_wall(_distance(a)) for a in axes)
    g = microtubule_geometry(axes, SHAPE, radius=16)
    model = MicrotubuleModel(g, 16, shared_profile=shared_profile)
    model.init_profiles_from_volume(volume)
    assert len(model.profiles) == (1 if shared_profile else 2)
    for profile in model.profiles:
        assert 10 <= profile.argmax() * model.bin_width <= 11
        assert profile[0] < 0.1 * profile.max()


@pytest.mark.parametrize("hand", [1, -1])
def test_lattice_from_volume(hand):
    axes = [_axis(y0=30.0), _axis(y0=66.0)]
    volume = sum(_lattice_wall(a, repeat=4.2, hand=hand) for a in axes)
    model = MicrotubuleModel(microtubule_geometry(axes, SHAPE, radius=16), 16)
    model.init_profiles_from_volume(volume)
    z, y, x = model.geometry.voxels.long().unbind(-1)

    def correlation():
        pair = torch.stack([model().detach(), volume[z, y, x]])
        return torch.corrcoef(pair)[0, 1]

    assert correlation() < 0.8  # radial profile only
    model.init_lattice_from_volume(volume, PIXEL_SPACING)
    assert model.lattice.hand == hand
    expected = torch.full((2,), 4.2)
    torch.testing.assert_close(model.lattice.repeat, expected, atol=0.03, rtol=0)
    assert model.lattice.twist.abs().max() * PIXEL_SPACING * 88 < 0.2  # radians
    assert correlation() > 0.95


def test_subtraction_keeps_what_is_inside():
    """The lattice goes, also from a wrong start; a lumenal particle stays."""
    torch.manual_seed(0)
    ts = _tilt_series()
    axis = _axis()
    wall = _lattice_wall(axis)
    lattice = _project_volume(ts, wall)
    zyx = torch.cartesian_prod(*[torch.arange(n).float() for n in SHAPE])
    blob = torch.exp(-0.5 * ((zyx - axis[40]).norm(dim=-1) / 2.5) ** 2).view(SHAPE)
    particle = _project_volume(ts, 3 * blob)
    images = lattice + particle
    shifted = axis + torch.tensor([1.0, -1.5, 0.0])  # 18 A off the axis
    volume = wall + 3 * blob
    kwargs = {"resolution": None, "n_shells": 1}
    model = model_microtubules(
        ts, images, volume, [shifted], PIXEL_SPACING, n_iterations=150,
        verbose=False, **kwargs,
    )  # fmt: skip
    subtracted, _, transfer = subtract_microtubules(
        ts, images, model, PIXEL_SPACING, **kwargs
    )
    assert transfer.shape == (9, 1)
    error = torch.cdist(model.axis().detach()[10:-10], axis).amin(-1)
    assert error.mean() < 0.5
    assert (subtracted - particle).square().sum() < 0.02 * lattice.square().sum()
    kept = (subtracted * particle).sum() / particle.square().sum()
    assert 0.7 < kept < 1.1
