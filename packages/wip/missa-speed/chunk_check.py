"""Do the 10 Å patch scores depend on the chunk size or the device?

Scores every patch at the start alignment with chunks 1, 4 and 8 on MPS and
chunk 8 on CPU, and prints the largest differences.
usage: python chunk_check.py
"""

import torch
from common import DEVICE, SAMPLE_THICKNESS, raw_stack, start_alignment
from torch_estimate_tomogram_misalignment import load_pretrained_model
from torch_tsa_minimize_learned_misalignment import (
    ScoringProblem,
    patch_positions,
    patch_scores,
    preprocess_images,
)

raw = raw_stack()
h, w = raw.shape[-2:]
results = {}
for device, chunk in ((DEVICE, 1), (DEVICE, 4), (DEVICE, 8), ("cpu", 8)):
    ts = start_alignment()
    ts.to(device)
    model = load_pretrained_model(3).to(device).eval().requires_grad_(False)
    problem = ScoringProblem(
        images=preprocess_images(raw.to(device)),
        pixel_spacing=10.0,
        positions=patch_positions((SAMPLE_THICKNESS, h * 10.0, w * 10.0), 10.0).to(
            device
        )[:32],
        model=model,
        chunk_size=chunk,
    )
    s, lp = patch_scores(ts, problem)
    results[(device, chunk)] = (s.cpu(), lp.cpu())
    print(device, chunk, f"mean score {s.mean():.5f}", flush=True)
ref = results[("cpu", 8)]
for key, (s, lp) in results.items():
    print(
        key,
        f"max |score diff| vs cpu {float((s - ref[0]).abs().max()):.2e}",
        f"max |log precision diff| {float((lp - ref[1]).abs().max()):.2e}",
    )
