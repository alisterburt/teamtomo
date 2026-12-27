"""Shared setup for the MissAlignment speed work: one tilt series, run on MPS.

Data: warpylib's test series 00254 (EMPIAR-10499, 41 tilts, 10 Å/px), the start
alignment from its Warp XML. The stack is centre-cropped to 624x648 so every
downsample gives even sizes. Set MISSA_DATA to the folder with 00254.xml and
00254.stack.mrc.
"""

from __future__ import annotations

import os
import statistics
import time
from pathlib import Path

import mrcfile
import torch
from torch_tilt_series import from_warp_xml
from torch_tsa_minimize_learned_misalignment import MovementGrid, patch_positions

DATA = Path(os.environ.get("MISSA_DATA", Path.home() / "Programming/missa-spike/data"))
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
CROP_HW = (624, 648)
SAMPLE_THICKNESS = 1500.0
DEVICE = torch.device("mps")


def raw_stack() -> torch.Tensor:
    data = torch.as_tensor(mrcfile.read(DATA / "00254.stack.mrc").copy()).float()
    h, w = data.shape[-2:]
    y0, x0 = (h - CROP_HW[0]) // 2, (w - CROP_HW[1]) // 2
    return data[:, y0 : y0 + CROP_HW[0], x0 : x0 + CROP_HW[1]].contiguous()


def start_alignment():
    return from_warp_xml(
        DATA / "00254.xml", pixel_spacing=10.0, apply_local_shifts=False
    )


IMAGE_SHAPE = (CROP_HW[0] * 10.0, CROP_HW[1] * 10.0)
POINTS = patch_positions((SAMPLE_THICKNESS, *IMAGE_SHAPE), 10.0, 96, 0.1)


def rebuild(state):
    ts = start_alignment()
    ts.sample_translations = state["translations"].clone()
    if state.get("nodes") is not None:
        ts.local_shifts_2d = MovementGrid(state["nodes"].clone(), IMAGE_SHAPE)
    return ts


def field_error(a, b, keep=None):
    """Gauge-free RMS (Å) of projected patch centres, a vs b, and per tilt.

    The projection of one least-squares 3D sample shift, which the score
    cannot see, is removed first (fitted on the kept tilts).
    """
    with torch.no_grad():
        diff = (a.project_points(POINTS) - b.project_points(POINTS)).double()
    p = b.projection_matrices[:, 1:3, :3].detach().double()
    if keep is not None:
        diff, p = diff[:, keep], p[keep]
    A = p.expand(diff.shape[0], -1, -1, -1).reshape(-1, 3)
    shift = torch.linalg.lstsq(A, diff.reshape(-1, 1)).solution
    res = (diff.reshape(-1, 1) - A @ shift).reshape(diff.shape)
    return res.pow(2).sum(-1).mean().sqrt().item(), res.pow(2).sum(-1).mean(0).sqrt()


def timed(fn, repeats=5, warmup=1):
    """Median wall time (s) of fn() on MPS over `repeats`, after `warmup`."""
    for _ in range(warmup):
        fn()
    torch.mps.synchronize()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        torch.mps.synchronize()
        times.append(time.perf_counter() - t)
    return statistics.median(times), times
