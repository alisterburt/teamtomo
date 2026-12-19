"""Model microtubules in 3D and subtract their projections from tilt images."""

import time

import torch
from torch_subtract_membranes_tilt_series import (
    apply_transfer,
    fit_transfer,
    lowpass_filter,
    project_voxels,
    radial_shells,
    voxel_projection_matrices,
)
from torch_tilt_series import TiltSeries

from torch_subtract_microtubules_tilt_series.geometry import microtubule_geometry
from torch_subtract_microtubules_tilt_series.model import MicrotubuleModel

WALL_RADIUS = 110.0  # Angstroms


def model_microtubules(
    tilt_series: TiltSeries,
    images: torch.Tensor,
    tomogram: torch.Tensor,
    traces: list[torch.Tensor],
    pixel_spacing: float,
    n_iterations: int = 100,
    tilts_per_iteration: int = 8,
    n_shells: int = 64,
    radius: float = 160.0,
    bin_width: float = 5.0,
    control_spacing: float = 500.0,
    learning_rate: float = 0.05,
    displacement_learning_rate: float = 0.5,
    shared_profile: bool = True,
    n_protofilaments: int | None = 13,
    resolution: float | None = 20.0,
    verbose: bool = True,
) -> MicrotubuleModel:
    """Build a 3D microtubule model and refine it against the tilt images.

    1. Geometry: the voxels within `radius` of each traced axis.
    2. Initial profile: tomogram density binned by distance from the axis.
    3. Refinement in tilt-image space: Adam on the profile, a smooth
       displacement of each axis and a smooth amplitude along it. Each step
       projects the model into a random subset of tilts, fits the per-tilt
       radial transfer in closed form, and minimises |I - T P|^2.
    4. After a third of the steps, once the axes are centred, the tubulin
       lattice is found in the tomogram and refined along with the rest.

    Lengths are in Angstroms.

    Parameters
    ----------
    tilt_series: TiltSeries
        Alignment of the tilt series (global alignment only is used).
    images: torch.Tensor
        `(t, h, w)` preprocessed tilt images at `pixel_spacing`.
    tomogram: torch.Tensor
        `(d, h, w)` tomogram at `pixel_spacing`, reconstructed from the tilt
        series.
    traces: list[torch.Tensor]
        `(n, 3)` zyx voxel coordinates of each microtubule axis in `tomogram`
        (`trace_microtubules`).
    pixel_spacing: float
        Pixel spacing of `images` and `tomogram`.
    n_iterations: int
        Refinement steps; 0 keeps the tomogram profile.
    tilts_per_iteration: int
        Tilts projected per refinement step.
    n_shells: int
        Radial shells of the transfer function.
    radius: float
        Radius of the modelled cylinder; a microtubule has an outer radius of
        about 125 A.
    bin_width: float
        Width of the profile bins.
    control_spacing: float
        Spacing of the control points of displacement and amplitude along
        each microtubule.
    learning_rate: float
        Adam learning rate of the amplitude; the profile uses 0.2 times it.
    displacement_learning_rate: float
        Adam learning rate of the axis displacement.
    shared_profile: bool
        One radial profile for all microtubules instead of one each. The
        lattice is always fitted to each microtubule.
    n_protofilaments: int | None
        Number of protofilaments of the (3-start) lattice. None models the
        radial profile only.
    resolution: float | None
        Low-pass cutoff of the fit: the residual is measured only up to
        1 / resolution. None fits all frequencies.
    verbose: bool
        Print progress.

    Returns
    -------
    model: MicrotubuleModel
    """
    start = time.perf_counter()
    volume_shape = (tomogram.shape[0], tomogram.shape[1], tomogram.shape[2])
    image_shape = (images.shape[-2], images.shape[-1])
    device = images.device
    geometry = microtubule_geometry(
        traces, volume_shape, radius / pixel_spacing, device=device
    )
    model = MicrotubuleModel(
        geometry,
        radius / pixel_spacing,
        bin_width=bin_width / pixel_spacing,
        control_spacing=control_spacing / pixel_spacing,
        shared_profile=shared_profile,
    )
    model.init_profiles_from_volume(tomogram)
    if verbose:
        print(
            f"{geometry.n_microtubules} microtubules, {len(geometry.voxels)} voxels "
            f"({time.perf_counter() - start:.1f} s)"
        )

    matrices = voxel_projection_matrices(tilt_series, volume_shape, pixel_spacing)
    images_rfft = torch.fft.rfft2(images)
    shells = radial_shells(image_shape, n_shells, device)
    weight = lowpass_filter(image_shape, pixel_spacing, resolution, device).square()
    optimiser = torch.optim.Adam(
        [
            {"params": [model.profiles], "lr": 0.2 * learning_rate},
            {
                "params": model.displacement.parameters(),
                "lr": displacement_learning_rate / pixel_spacing,  # voxels
            },
            {
                "params": model.lattice_shift.parameters(),
                "lr": displacement_learning_rate / pixel_spacing,
            },
            {
                "params": model.lattice_rotation.parameters(),
                "lr": displacement_learning_rate / WALL_RADIUS,  # radians
            },
            {"params": [model.lattice_profiles], "lr": 0.2 * learning_rate},
            {"params": model.amplitude.parameters()},
        ],
        lr=learning_rate,
    )
    for i in range(n_iterations):
        if i == n_iterations // 3 and n_protofilaments is not None:
            model.init_lattice_from_volume(
                tomogram, pixel_spacing, n_protofilaments=n_protofilaments
            )
            if verbose and model.lattice is not None:
                repeats = (model.lattice.repeat * pixel_spacing).tolist()
                print("monomer repeats (A):", [round(r, 2) for r in repeats])
        tilts = torch.randperm(len(images))[:tilts_per_iteration].to(device)
        projections = project_voxels(
            model(), geometry.voxels, matrices[tilts], image_shape
        )
        projections_rfft = torch.fft.rfft2(projections)
        transfer = fit_transfer(
            images_rfft[tilts], projections_rfft.detach(), shells, n_shells
        )
        residual = images_rfft[tilts] - apply_transfer(
            projections_rfft, transfer, shells
        )
        loss = (residual.abs().square() * weight).mean() / (
            images_rfft[tilts].abs().square() * weight
        ).mean()
        optimiser.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        optimiser.step()
        if verbose and (i % 10 == 0 or i == n_iterations - 1):
            print(f"step {i:4d}  relative residual {loss.item():.5f}")
    if verbose:
        print(f"modelled microtubules in {time.perf_counter() - start:.1f} s")
    return model


@torch.no_grad()
def subtract_microtubules(
    tilt_series: TiltSeries,
    images: torch.Tensor,
    model: MicrotubuleModel,
    pixel_spacing: float,
    n_shells: int = 64,
    resolution: float | None = 20.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project the model, fit it to each tilt and subtract it.

    Parameters
    ----------
    tilt_series: TiltSeries
        Alignment of the tilt series.
    images: torch.Tensor
        `(t, h, w)` preprocessed tilt images at `pixel_spacing`.
    model: MicrotubuleModel
        Microtubule model from `model_microtubules`.
    pixel_spacing: float
        Pixel spacing of images and model, in Angstroms.
    n_shells: int
        Radial shells of the per-tilt transfer; 1 fits a single scale.
    resolution: float | None
        Low-pass cutoff of the subtracted images, in Angstroms, as in
        `model_microtubules`. None subtracts all frequencies.

    Returns
    -------
    subtracted, microtubules, transfer: tuple[torch.Tensor, ...]
        `(t, h, w)` images minus microtubules, `(t, h, w)` fitted microtubule
        images and `(t, n_shells)` transfer per tilt.
    """
    g = model.geometry
    image_shape = (images.shape[-2], images.shape[-1])
    matrices = voxel_projection_matrices(tilt_series, g.shape, pixel_spacing)
    projections = project_voxels(model(), g.voxels, matrices, image_shape)
    projections_rfft = torch.fft.rfft2(projections)
    shells = radial_shells(image_shape, n_shells, images.device)
    transfer = fit_transfer(torch.fft.rfft2(images), projections_rfft, shells, n_shells)
    lowpass = lowpass_filter(image_shape, pixel_spacing, resolution, images.device)
    microtubules = torch.fft.irfft2(
        apply_transfer(projections_rfft, transfer, shells) * lowpass, s=image_shape
    )
    return images - microtubules, microtubules, transfer
