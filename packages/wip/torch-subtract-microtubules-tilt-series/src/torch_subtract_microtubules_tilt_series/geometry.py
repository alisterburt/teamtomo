"""Cylindrical coordinates of the voxels around microtubule axes."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class MicrotubuleGeometry:
    """Voxels within some radius of microtubule axes, in a (d, h, w) volume.

    Each axis is cut into slices, one per voxel of arc length. A voxel close
    to two microtubules appears twice, once for each, so the densities of
    neighbours add up.

    Attributes
    ----------
    voxels: torch.Tensor
        `(n, 3)` int32 zyx voxel indices.
    slice_index: torch.Tensor
        `(n,)` long index of the axis slice each voxel lies in.
    radial: torch.Tensor
        `(n, 2)` position of each voxel in its slice, relative to the axis,
        in voxels.
    along: torch.Tensor
        `(n,)` position of each voxel along the axis, relative to the centre
        of its slice, in voxels.
    slice_label: torch.Tensor
        `(s,)` long microtubule index of each slice.
    centre: torch.Tensor
        `(s, 3)` zyx position of the axis in each slice.
    frame: torch.Tensor
        `(s, 2, 3)` the two unit vectors spanning each slice. They are
        transported along the axis without twisting around it.
    shape: tuple[int, int, int]
        Shape of the volume.
    """

    voxels: torch.Tensor
    slice_index: torch.Tensor
    radial: torch.Tensor
    along: torch.Tensor
    slice_label: torch.Tensor
    centre: torch.Tensor
    frame: torch.Tensor
    shape: tuple[int, int, int]

    @property
    def n_microtubules(self) -> int:
        """Number of microtubules."""
        return int(self.slice_label[-1]) + 1

    @property
    def arc_length(self) -> torch.Tensor:
        """`(n,)` position of each voxel along its microtubule, in voxels."""
        lengths = torch.bincount(self.slice_label)
        first = lengths.cumsum(0) - lengths
        slice_number = (
            torch.arange(len(self.slice_label), device=first.device)
            - first[self.slice_label]
        )
        return slice_number[self.slice_index] + self.along


def _tangents(trace: torch.Tensor) -> torch.Tensor:
    return F.normalize(torch.gradient(trace, dim=0)[0], dim=-1)


def _transported_frame(tangents: torch.Tensor) -> torch.Tensor:
    """`(s, 2, 3)` normal vectors carried along a curve without twist."""
    t0 = tangents[0]
    e1 = torch.linalg.cross(t0, torch.eye(3)[t0.abs().argmin()])
    frame = torch.empty(len(tangents), 2, 3)
    for i, t in enumerate(tangents):
        e1 = F.normalize(e1 - (e1 @ t) * t, dim=-1)
        frame[i, 0], frame[i, 1] = e1, torch.linalg.cross(t, e1)
    return frame


def microtubule_geometry(
    traces: list[torch.Tensor],
    shape: tuple[int, int, int],
    radius: float,
    device: torch.device | str = "cpu",
) -> MicrotubuleGeometry:
    """Find the voxels within `radius` of each axis and their slice coordinates.

    Parameters
    ----------
    traces: list[torch.Tensor]
        `(n, 3)` zyx voxel coordinates per microtubule, one point per voxel
        of arc length (`trace_microtubules`).
    shape: tuple[int, int, int]
        Shape of the volume.
    radius: float
        Largest distance from the axis, in voxels.
    device: torch.device | str
        Device of the result.

    Returns
    -------
    geometry: MicrotubuleGeometry
    """
    if not traces:
        raise ValueError("no microtubules to model")
    half = int(radius) + 1
    window = 2 * half  # slices per block
    upper = torch.tensor(shape) - 1
    voxels, slice_index, radial, alongs = [], [], [], []
    labels, centres, frames = [], [], []
    first = 0
    for label, trace in enumerate(t.detach().cpu().float() for t in traces):
        tangent = _tangents(trace)
        frame = _transported_frame(tangent)
        for start in range(0, len(trace), window):
            stop = min(start + window, len(trace))
            lo = (trace[start:stop].amin(0) - half).floor().long().clamp(min=0)
            hi = torch.minimum(trace[start:stop].amax(0).ceil().long() + half, upper)
            if (hi < lo).any():
                continue
            zyx = torch.cartesian_prod(
                *(torch.arange(a, b + 1) for a, b in zip(lo, hi, strict=True))
            )
            # nearest slice, also looking past this block: a voxel belongs to
            # the block that contains its nearest slice
            a, b = max(0, start - half), min(len(trace), stop + half)
            distance, nearest = torch.cdist(zyx.float(), trace[a:b]).min(dim=-1)
            nearest += a
            offset = zyx - trace[nearest]
            along = (offset * tangent[nearest]).sum(-1)
            keep = (
                (distance <= radius)
                & (nearest >= start)
                & (nearest < stop)
                & ((nearest > 0) | (along >= -0.5))  # flat ends
                & ((nearest < len(trace) - 1) | (along <= 0.5))
            )
            nearest = nearest[keep]
            voxels.append(zyx[keep].int())
            slice_index.append(first + nearest)
            alongs.append(along[keep])
            radial.append(torch.einsum("nj,nij->ni", offset[keep], frame[nearest]))
        labels.append(torch.full((len(trace),), label))
        centres.append(trace)
        frames.append(frame)
        first += len(trace)
    return MicrotubuleGeometry(
        voxels=torch.cat(voxels).to(device),
        slice_index=torch.cat(slice_index).to(device),
        radial=torch.cat(radial).to(device),
        along=torch.cat(alongs).to(device),
        slice_label=torch.cat(labels).to(device),
        centre=torch.cat(centres).to(device),
        frame=torch.cat(frames).to(device),
        shape=shape,
    )
