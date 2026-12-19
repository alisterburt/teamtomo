"""Trace microtubule axes through a probability map.

A segmented microtubule is a cylinder about 250 A wide, so a Gaussian-smoothed
probability map has a ridge along its axis. Each axis is followed from its
best seed in both directions: step along the tangent, then move back onto the
ridge by mean shift in the plane normal to the tangent. The tangent carries
the trace past neighbours and crossings, which a skeleton would join.
"""

import numpy as np
import torch
from scipy import interpolate, ndimage


def trace_microtubules(
    probabilities: torch.Tensor,
    pixel_spacing: float,
    sigma: float = 45.0,
    threshold: float = 0.3,
    step: float = 40.0,
    max_turn: float = 25.0,
    exclusion_radius: float = 110.0,
    min_length: float = 500.0,
    smoothing: float = 10.0,
) -> list[torch.Tensor]:
    """Trace the axis of every microtubule in a segmentation.

    All lengths are in Angstroms.

    Parameters
    ----------
    probabilities: torch.Tensor
        `(d, h, w)` microtubule probabilities in [0, 1], e.g. the
        `microtubule` feature of torch-segment-tomogram.
    pixel_spacing: float
        Voxel size of `probabilities`.
    sigma: float
        Width of the Gaussian smoothing that turns a cylinder into a ridge.
    threshold: float
        Traces start and continue where the smoothed probability is above this.
    step: float
        Step along the axis.
    max_turn: float
        A trace ends if following the ridge turns it by more than this many
        degrees in one step.
    exclusion_radius: float
        No other trace enters this distance of a traced axis.
    min_length: float
        Shorter traces are dropped.
    smoothing: float
        RMS deviation allowed between the traced points and the smoothing
        spline through them.

    Returns
    -------
    traces: list[torch.Tensor]
        One `(n, 3)` tensor of zyx voxel coordinates per microtubule, one
        point per voxel of arc length, on the CPU. Longest first.
    """
    p = probabilities.detach().cpu().float().numpy()
    sigma, step, exclusion_radius, min_length, smoothing = (
        x / pixel_spacing
        for x in (sigma, step, exclusion_radius, min_length, smoothing)
    )
    smoothed = ndimage.gaussian_filter(p, sigma)
    candidates = np.argwhere(smoothed > threshold)
    score = smoothed[tuple(candidates.T)]
    order = np.argsort(-score)
    candidates = candidates[order].astype(np.float32)
    max_shift = step * np.tan(np.deg2rad(max_turn))

    traces: list[np.ndarray] = []
    claimed = np.empty((0, 3))  # points of accepted traces
    while len(candidates):
        seed = candidates[0].astype(np.float64)
        tangent = _ridge_direction(smoothed, candidates[0].astype(int))
        seed, _ = _recentre(p, seed, tangent, sigma)
        halves = [
            _follow(
                p, smoothed, seed, sign * tangent, sigma, step, threshold, max_shift,
                claimed, exclusion_radius,
            )
            for sign in (-1, 1)
        ]  # fmt: skip
        points = np.concatenate([halves[0][::-1], seed[None], halves[1]])
        length = np.linalg.norm(np.diff(points, axis=0), axis=-1).sum()
        if length >= min_length and len(points) >= 4:
            trace = _smooth_resample(points, smoothing)
            traces.append(trace)
            claimed = np.concatenate([claimed, trace])
        # these candidates are explained by this trace (or lead nowhere)
        near = _distance_to(candidates, points) < exclusion_radius
        near[0] = True
        candidates = candidates[~near]

    traces.sort(key=len, reverse=True)
    return [torch.as_tensor(t, dtype=torch.float32) for t in traces]


def _distance_to(x: np.ndarray, points: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree

    return np.asarray(cKDTree(points).query(x)[0])


def _ridge_direction(smoothed: np.ndarray, zyx: np.ndarray) -> np.ndarray:
    """Direction of least curvature of log(smoothed) at a voxel."""
    h = 2  # finite-difference step, voxels
    lo = np.clip(zyx - h, 0, None)
    pad = [
        (max(0, h - i), max(0, i + h + 1 - n))
        for i, n in zip(zyx, smoothed.shape, strict=True)
    ]
    box = smoothed[tuple(slice(a, i + h + 1) for a, i in zip(lo, zyx, strict=True))]
    f = np.log(np.pad(box, pad, mode="edge").clip(1e-6))[::h, ::h, ::h]  # 3 x 3 x 3
    hessian = np.empty((3, 3))
    eye = np.eye(3, dtype=int)
    for i in range(3):
        hessian[i, i] = f[tuple(1 + eye[i])] - 2 * f[1, 1, 1] + f[tuple(1 - eye[i])]
        for j in range(i):
            hessian[i, j] = hessian[j, i] = 0.25 * (
                f[tuple(1 + eye[i] + eye[j])]
                - f[tuple(1 + eye[i] - eye[j])]
                - f[tuple(1 - eye[i] + eye[j])]
                + f[tuple(1 - eye[i] - eye[j])]
            )
    return np.linalg.eigh(hessian)[1][:, -1]


def _recentre(
    p: np.ndarray, x: np.ndarray, tangent: np.ndarray, sigma: float, n_iter: int = 5
) -> tuple[np.ndarray, float]:
    """Mean shift onto the ridge in the plane normal to `tangent`.

    The fixed points of a Gaussian mean shift are the maxima of the
    Gaussian-smoothed density. Returns the new point and the distance moved.
    """
    e1 = np.cross(tangent, np.eye(3)[np.abs(tangent).argmin()])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(tangent, e1)
    half = int(np.ceil(2.5 * sigma))
    a, b = np.meshgrid(*[np.arange(-half, half + 1)] * 2, indexing="ij")
    disc = a.ravel()[:, None] * e1 + b.ravel()[:, None] * e2
    gaussian = np.exp(-0.5 * (disc**2).sum(-1) / sigma**2)
    start = x
    for _ in range(n_iter):
        values = ndimage.map_coordinates(p, (x + disc).T, order=1)
        weights = gaussian * values
        if weights.sum() < 1e-6:
            break
        x = x + (weights[:, None] * disc).sum(0) / weights.sum()
    return x, float(np.linalg.norm(x - start))


def _follow(
    p: np.ndarray,
    smoothed: np.ndarray,
    x: np.ndarray,
    tangent: np.ndarray,
    sigma: float,
    step: float,
    threshold: float,
    max_shift: float,
    claimed: np.ndarray,
    exclusion_radius: float,
) -> np.ndarray:
    """Follow the ridge from x in the direction of tangent until it ends."""
    points: list[np.ndarray] = []
    upper = np.array(p.shape) - 1
    for _ in range(int(4 * sum(p.shape) / step)):
        new, shift = _recentre(p, x + step * tangent, tangent, sigma)
        if shift > max_shift or (new < 0).any() or (new > upper).any():
            break
        if ndimage.map_coordinates(smoothed, new[:, None], order=1)[0] < threshold:
            break
        if len(claimed) and _distance_to(new[None], claimed)[0] < exclusion_radius:
            break
        direction = (new - x) / np.linalg.norm(new - x)
        tangent = tangent + direction
        tangent /= np.linalg.norm(tangent)
        points.append(new)
        x = new
    return np.array(points).reshape(-1, 3)


def _smooth_resample(points: np.ndarray, smoothing: float) -> np.ndarray:
    """Smoothing spline through points, sampled once per voxel of arc length."""
    tck, _ = interpolate.splprep(points.T, s=len(points) * smoothing**2)
    fine = np.stack(interpolate.splev(np.linspace(0, 1, 20 * len(points)), tck), -1)
    arc = np.r_[0, np.linalg.norm(np.diff(fine, axis=0), axis=-1).cumsum()]
    s = np.arange(0, arc[-1], 1.0)
    return np.stack([np.interp(s, arc, fine[:, i]) for i in range(3)], -1)
