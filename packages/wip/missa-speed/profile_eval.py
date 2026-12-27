"""Profile one loss evaluation per resolution level on MPS (median of repeats).

Splits a chunk's time into reconstruction, network forward and the backward
pass, times a whole evaluation, and prints the precision distribution of the
patches at the start alignment (for pruning).
usage: python profile_eval.py [chunk_size]
"""

import json
import sys

import torch
from common import DEVICE, OUT, SAMPLE_THICKNESS, raw_stack, start_alignment, timed
from torch_estimate_tomogram_misalignment import load_pretrained_model
from torch_tsa_minimize_learned_misalignment import (
    ScoringProblem,
    crop_for_downsampling,
    evaluate,
    fourier_downsample,
    patch_positions,
    patch_scores,
    preprocess_images,
)
from torch_tsa_minimize_learned_misalignment._objective import (
    normalise_patches,
    reconstruct_patches,
)

chunk = int(sys.argv[1]) if len(sys.argv) > 1 else 16
raw = raw_stack().to(DEVICE)
out = {}
for iteration, down in ((1, 3), (2, 2), (3, 1)):
    ts = start_alignment()
    ts.to(DEVICE)
    model = load_pretrained_model(iteration).to(DEVICE).eval().requires_grad_(False)
    stack = fourier_downsample(crop_for_downsampling(raw, down), down)
    spacing = 10.0 * down
    h, w = raw.shape[-2:]
    problem = ScoringProblem(
        images=preprocess_images(stack),
        pixel_spacing=spacing,
        positions=patch_positions((SAMPLE_THICKNESS, h * 10.0, w * 10.0), spacing).to(
            DEVICE
        ),
        model=model,
        chunk_size=chunk,
    )
    n = len(problem.positions)
    delta = torch.zeros_like(ts.sample_translations, requires_grad=True)
    base = ts.sample_translations.detach().clone()

    def full():
        delta.grad = None
        ts.sample_translations = base + delta
        evaluate(ts, problem)

    part = problem.positions[:chunk]

    def recon():
        with torch.no_grad():
            ts.sample_translations = base
            reconstruct_patches(ts, problem, part)

    def recon_net():
        with torch.no_grad():
            ts.sample_translations = base
            model(normalise_patches(reconstruct_patches(ts, problem, part))[:, None])

    def recon_net_back():
        delta.grad = None
        ts.sample_translations = base + delta
        s, lp = model(
            normalise_patches(reconstruct_patches(ts, problem, part))[:, None]
        )
        (s * lp.exp().detach()).sum().backward()

    torch.mps.empty_cache()
    t_full, all_full = timed(full, repeats=5)
    t_r, _ = timed(recon, repeats=5)
    t_rn, _ = timed(recon_net, repeats=5)
    t_rnb, _ = timed(recon_net_back, repeats=5)
    mem = torch.mps.driver_allocated_memory() / 2**30
    _, lp = patch_scores(ts, problem)
    p = lp.cpu().double().exp()
    ps = p.sort(descending=True).values
    cum = ps.cumsum(0) / ps.sum()
    need = {f: int((cum < f).sum()) + 1 for f in (0.9, 0.95, 0.99)}
    k = len(part)
    row = {
        "pixel": spacing,
        "patches": n,
        "chunk": k,
        "eval_s": t_full,
        "eval_runs": all_full,
        "per_patch_ms": {
            "reconstruct": 1e3 * t_r / k,
            "network_forward": 1e3 * (t_rn - t_r) / k,
            "backward": 1e3 * (t_rnb - t_rn) / k,
        },
        "driver_memory_gb": mem,
        "patches_for_precision": need,
        "precision_max_over_median": float(ps[0] / ps.median()),
    }
    out[f"{spacing:g}A"] = row
    print(json.dumps(row | {"eval_runs": [round(x, 2) for x in all_full]}), flush=True)
(OUT / f"profile_chunk{chunk}.json").write_text(json.dumps(out, indent=1))
