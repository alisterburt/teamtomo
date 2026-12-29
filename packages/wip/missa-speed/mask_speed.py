"""Time one loss evaluation per resolution level with and without the sample mask.

Median of 5 evaluations (forward and backward) at each level, with every patch
and with the patches results/sample_mask.pt keeps at several min_sample_fraction
values. Writes results/mask_speed.json.
usage: python mask_speed.py
"""

import json

import torch
from common import DEVICE, IMAGE_SHAPE, OUT, SAMPLE_THICKNESS, raw_stack, start_alignment, timed
from torch_estimate_tomogram_misalignment import load_pretrained_model
from torch_tsa_minimize_learned_misalignment import (
    ScoringProblem,
    crop_for_downsampling,
    evaluate,
    fourier_downsample,
    patch_positions,
    preprocess_images,
    select_sample_patches,
)

CHUNK = 4
raw = raw_stack().to(DEVICE)
mask = torch.load(OUT / "sample_mask.pt")["sample"].to(DEVICE)
volume = (SAMPLE_THICKNESS, *IMAGE_SHAPE)
rows = []
for iteration, down in ((1, 3), (2, 2), (3, 1)):
    ts = start_alignment()
    ts.to(DEVICE)
    model = load_pretrained_model(iteration).to(DEVICE).eval().requires_grad_(False)
    spacing = 10.0 * down
    full = ScoringProblem(
        images=preprocess_images(fourier_downsample(crop_for_downsampling(raw, down), down)),
        pixel_spacing=spacing,
        positions=patch_positions(volume, spacing).to(DEVICE),
        model=model,
        chunk_size=CHUNK,
    )
    base = ts.sample_translations.detach().clone()
    delta = torch.zeros_like(base, requires_grad=True)
    for fraction in (None, 0.1, 0.25, 0.5):
        problem = (
            full if fraction is None else select_sample_patches(full, mask, volume, fraction)
        )

        def once(problem=problem):
            delta.grad = None
            ts.sample_translations = base + delta
            evaluate(ts, problem)

        seconds, _ = timed(once, repeats=5, warmup=1)
        row = {
            "pixel": spacing,
            "min_sample_fraction": fraction,
            "patches": len(problem.positions),
            "of": len(full.positions),
            "eval_s": round(seconds, 3),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
(OUT / "mask_speed.json").write_text(json.dumps(rows, indent=1))
