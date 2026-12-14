"""Shared setup for the MissAlignment parity spike: warpylib vs teamtomo subvolumes.

Test data: warpylib's own test tilt series (``testdata/00254``, EMPIAR-10499,
41 tilts, 10 Å/px, Warp global alignment, all deformation grids trivial).
10 Å/px is exactly the downsample-1 pixel size the pretrained easymode
networks expect, so downsample 3/2/1 give 30/20/10 Å as in
``miss_alignment.pretrained.PRETRAINED_ITERATION_SETTINGS``.

The stack is centre-cropped 630x652 -> 624x648 so that every downsample
(1, 2, 3) gives even integer image sizes; warpylib's ``size_rounding_factors``
are then exactly 1 and both reconstructors see identical pixel geometry.

Frames:
- warpylib: coords are (x, y, z) Å from the volume corner.
- teamtomo: points are (z, y, x) Å relative to the volume centre, Warp z
  flip handled by ``from_warp_xml`` (``levelled2tomo``).
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import einops
import mrcfile
import torch
from torch_fourier_slice import insert_central_slices_rfft_3d_multichannel
from torch_grid_utils import fftfreq_grid
from torch_reconstruct_tomogram.projection import _extract_particle_tilt_series
from torch_reconstruct_tomogram.reconstruct import _reconstruct_subvolume
from torch_tilt_series import from_warp_xml, preprocess_tilt_series_images
from torch_tilt_series.io import _warp_local_shifts_2d
from warpylib import TiltSeries as WarpTiltSeries
from warpylib.ops import rescale
from warpylib.ops.preprocess_tilt_data import preprocess_tilt_data

DATA = Path(os.environ.get("MISSA_DATA", Path.home() / "Programming/missa-spike/data"))
XML = DATA / "00254.xml"
STACK = DATA / "00254.stack.mrc"
FIG = Path(__file__).parent / "figures"
STACK_PIXEL = 10.0
CROP_HW = (624, 648)
VOLUME_Z = 1500.0  # Å; sample thickness assumed for the position grid
PATCH = 96
OVERLAP = 0.1
# pretrained schedule: iteration -> downsample
ITER_DOWNSAMPLE = {1: 3, 2: 2, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1}

torch.set_num_threads(max(1, os.cpu_count() - 2))


def raw_stack() -> torch.Tensor:
    data = torch.as_tensor(mrcfile.read(STACK).copy()).float()
    h, w = data.shape[-2:]
    ch, cw = CROP_HW
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return data[:, y0 : y0 + ch, x0 : x0 + cw].contiguous()


def image_dims_physical() -> torch.Tensor:
    """(x, y) Å."""
    return torch.tensor([CROP_HW[1] * STACK_PIXEL, CROP_HW[0] * STACK_PIXEL])


def volume_dims_physical() -> torch.Tensor:
    """(x, y, z) Å."""
    return torch.tensor([*image_dims_physical().tolist(), VOLUME_Z])


def downsampled_images(downsample: int) -> tuple[torch.Tensor, float]:
    """miss_alignment.data.io._load_metadata_and_stack, minus the XML."""
    images = raw_stack()
    pixel = STACK_PIXEL
    if downsample > 1:
        pixel = STACK_PIXEL * downsample
        images = rescale(
            images,
            size=(
                (images.shape[-2] // downsample + 1) // 2 * 2,
                (images.shape[-1] // downsample + 1) // 2 * 2,
            ),
        )
    return images, pixel


def warp_preprocess(images: torch.Tensor) -> torch.Tensor:
    """Exactly what MissAlignment does before alignment and training."""
    return preprocess_tilt_data(
        tilt_data=images, normalize=True, invert=False, subvolume_size=PATCH
    )


def tt_preprocess(images: torch.Tensor) -> torch.Tensor:
    """teamtomo-native equivalent: plane, hard high-pass at 1/96 cyc/px, no low-pass."""
    return preprocess_tilt_series_images(images, low=1.0 / PATCH, high=0.5, falloff=0.0)


def warp_tilt_series(images: torch.Tensor, pixel: float) -> WarpTiltSeries:
    ts = WarpTiltSeries(str(XML))
    ts.image_dimensions_physical = image_dims_physical()
    ts.volume_dimensions_physical = volume_dims_physical()
    ts.size_rounding_factors = torch.tensor(
        [
            images.shape[-1] * pixel / ts.image_dimensions_physical[0],
            images.shape[-2] * pixel / ts.image_dimensions_physical[1],
            1.0,
        ]
    )
    return ts


def tt_tilt_series(pixel: float):
    return from_warp_xml(XML, pixel_spacing=pixel, apply_local_shifts=False)


def position_grid(pixel: float) -> torch.Tensor:
    """miss_alignment.alignment.tilt_series.generate_position_grid -> (n, xyz) Å."""
    stride = int(PATCH * (1 - OVERLAP))
    per_dim = []
    for s in volume_dims_physical().tolist():
        n_px = s / pixel
        n = 1 if n_px <= PATCH else math.ceil((n_px - PATCH) / stride) + 1
        per_dim.append(
            torch.tensor([s / 2])
            if n == 1
            else torch.linspace(PATCH * pixel / 2, s - PATCH * pixel / 2, n)
        )
    grid = torch.stack(torch.meshgrid(*per_dim, indexing="ij"), -1)
    return einops.rearrange(grid, "a b c xyz -> (a b c) xyz")


def xyz_to_tt_zyx(xyz: torch.Tensor) -> torch.Tensor:
    centred = xyz - volume_dims_physical() / 2
    return centred.flip(-1)


def recon_warp(ts: WarpTiltSeries, images, xyz, pixel, batch=16) -> torch.Tensor:
    out = []
    for i in range(0, len(xyz), batch):
        out.append(
            ts.reconstruct_subvolumes_single(
                tilt_data=images,
                coords=xyz[i : i + batch],
                pixel_size=pixel,
                size=PATCH,
                apply_ctf=False,
                oversampling=2.0,
            )
        )
    return torch.cat(out)


def recon_tt(ts, images, xyz, batch=16, **variant) -> torch.Tensor:
    zyx = xyz_to_tt_zyx(xyz)
    out = []
    for i in range(0, len(zyx), batch):
        if variant:
            out.append(recon_tt_variant(ts, images, zyx[i : i + batch], **variant))
        else:
            out.append(_reconstruct_subvolume(ts, images, zyx[i : i + batch], PATCH))
    return torch.cat(out)


def recon_tt_variant(
    ts,
    images,
    zyx,
    sidelength: int = PATCH,
    weight_mode: str = "teamtomo",
    sinc2: bool = True,
    fftfreq_max: float = 0.5,
):
    """Copy of torch_reconstruct_tomogram._reconstruct_subvolume (output pixel ==
    input pixel) with the conventions that differ from warpylib made switchable.

    weight_mode:
      'teamtomo': divide by the weight where weight > 1e-3
      'warp':     data * clamp(w, 0, 1) / clamp(w, 1e-6), i.e. divide by
                  max(w, 1): sparsely sampled voxels (w < 1) are NOT boosted
    sinc2: divide the real-space result by sinc^2 (teamtomo does, warpylib's
           MissAlignment path does not)
    fftfreq_max: insertion cutoff (teamtomo 0.5; warpylib/torch-projectors fills
           the whole rfft box incl. corners -> use a value > sqrt(3)/2)
    """
    pad = 2 * sidelength
    rot = torch.linalg.pinv(ts.projection_matrices[:, :3, :3] @ ts.tomo2sample[:3, :3])
    tilts_rfft = _extract_particle_tilt_series(ts, images, zyx, pad, return_rfft=True)
    tilts_rfft = einops.rearrange(tilts_rfft, "p t h w -> t p h w")
    vol_rfft, w = insert_central_slices_rfft_3d_multichannel(
        image_rfft=tilts_rfft,
        volume_shape=(pad,) * 3,
        rotation_matrices=rot,
        zyx_matrices=True,
        fftfreq_max=fftfreq_max,
    )
    if weight_mode == "teamtomo":
        valid = w > 1e-3
        vol_rfft[valid] /= w[valid]
    elif weight_mode == "warp":
        vol_rfft = vol_rfft * w.clamp(0, 1) / w.clamp_min(1e-6)
    else:
        raise ValueError(weight_mode)
    vol = torch.fft.irfftn(vol_rfft, s=(pad,) * 3, dim=(-3, -2, -1))
    vol = torch.fft.fftshift(vol, dim=(-3, -2, -1))
    if sinc2:
        grid = fftfreq_grid(image_shape=(pad,) * 3, rfft=False, fftshift=True, norm=True)
        vol = vol / torch.sinc(grid) ** 2
    lo = pad // 2 - sidelength // 2
    return vol[..., lo : lo + sidelength, lo : lo + sidelength, lo : lo + sidelength]


def normalize(v: torch.Tensor) -> torch.Tensor:
    """MissAlignment: per-patch mean 0, (unbiased) std 1."""
    m = v.mean(dim=(-3, -2, -1), keepdim=True)
    s = v.std(dim=(-3, -2, -1), keepdim=True)
    return (v - m) / s.clamp(min=1e-6)


def score(model, vols: torch.Tensor, batch=16):
    """-> (scores, log_precisions, precision-weighted mean) as in optimize_global."""
    s, lp = [], []
    for i in range(0, len(vols), batch):
        a, b = model(normalize(vols[i : i + batch])[:, None])
        s.append(a.reshape(-1))
        lp.append(b.reshape(-1))
    s, lp = torch.cat(s), torch.cat(lp)
    p = lp.exp().detach()
    return s, lp, (s * p).sum() / p.sum()


# ---------------------------------------------------------------- perturbations
def per_tilt_shifts(n_tilts, sigma_A, seed) -> torch.Tensor:
    """(n_tilts, 2) (dx, dy) Å, N(0, sigma); zero-tilt kept fixed like the
    zero-tilt recentring in optimize_global."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n_tilts, 2, generator=g) * sigma_A


def grid_nodes(n_tilts, sigma_A, seed, shape=(3, 3)) -> tuple[torch.Tensor, torch.Tensor]:
    """Random (n_tilts, 3, 3) node values in Å for GridMovementX/Y."""
    g = torch.Generator().manual_seed(10_000 + seed)
    gx = torch.randn(n_tilts, *shape, generator=g) * sigma_A
    gy = torch.randn(n_tilts, *shape, generator=g) * sigma_A
    return gx, gy


def apply_shifts_warp(ts: WarpTiltSeries, d: torch.Tensor):
    ts.tilt_axis_offset_x = ts.tilt_axis_offset_x + d[:, 0]
    ts.tilt_axis_offset_y = ts.tilt_axis_offset_y + d[:, 1]


def apply_shifts_tt(ts, d: torch.Tensor):
    ts.sample_translations = ts.sample_translations + d.flip(-1)  # (y, x)


def apply_grid_warp(ts: WarpTiltSeries, gx, gy):
    from warpylib.cubic_grid import CubicGrid

    n, gh, gw = gx.shape
    ts.grid_movement_x = CubicGrid((gw, gh, n), gx.reshape(-1).clone())
    ts.grid_movement_y = CubicGrid((gw, gh, n), gy.reshape(-1).clone())


def apply_grid_tt(ts, gx, gy):
    n = gx.shape[0]
    import numpy as np

    ts.local_shifts_2d = _warp_local_shifts_2d(
        gx.numpy(), gy.numpy(), np.arange(n), image_dims_physical().tolist(), "cpu"
    )


# ---------------------------------------------------------------- metrics
def pearson(a, b):
    a = a.flatten(1) - a.flatten(1).mean(1, keepdim=True)
    b = b.flatten(1) - b.flatten(1).mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))


def shells(n):
    g = fftfreq_grid(image_shape=(n,) * 3, rfft=True, norm=True)
    return (g * n).round().long().clamp(max=n // 2)


def fsc(a, b):
    """mean over patches; (n//2+1,) curve."""
    n = a.shape[-1]
    fa, fb = torch.fft.rfftn(a, dim=(-3, -2, -1)), torch.fft.rfftn(b, dim=(-3, -2, -1))
    idx = shells(n).flatten()
    k = n // 2 + 1
    num = torch.zeros(len(a), k).index_add_(1, idx, (fa * fb.conj()).real.flatten(1))
    da = torch.zeros(len(a), k).index_add_(1, idx, fa.abs().flatten(1) ** 2)
    db = torch.zeros(len(a), k).index_add_(1, idx, fb.abs().flatten(1) ** 2)
    return (num / (da * db).sqrt().clamp_min(1e-12)).mean(0)


def power(a):
    """radially averaged power of normalised patches, mean over patches."""
    n = a.shape[-1]
    fa = torch.fft.rfftn(normalize(a), dim=(-3, -2, -1))
    idx = shells(n).flatten()
    k = n // 2 + 1
    p = torch.zeros(len(a), k).index_add_(1, idx, fa.abs().flatten(1) ** 2)
    c = torch.zeros(k).index_add_(0, idx, torch.ones_like(idx, dtype=torch.float))
    return (p / c).mean(0)
