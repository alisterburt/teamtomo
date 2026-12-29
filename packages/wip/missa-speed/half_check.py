"""Half precision for the scoring network on MPS: speed and gradient agreement.

Reconstructs 8 real 10 Å patches of 00254, then times the network's forward plus
input-gradient backward (median of 7) in float32, float16 autocast and bfloat16
autocast, and compares scores, log precisions and input gradients with float32.
Writes results/half_check.json.
usage: python half_check.py
"""

import json

import torch
from common import DEVICE, OUT, POINTS, raw_stack, start_alignment, timed
from torch_estimate_tomogram_misalignment import load_pretrained_model
from torch_tsa_minimize_learned_misalignment import ScoringProblem, preprocess_images
from torch_tsa_minimize_learned_misalignment._objective import (
    normalise_patches,
    reconstruct_patches,
)

N = 8
ts = start_alignment()
ts.to(DEVICE)
model = load_pretrained_model(3).to(DEVICE).eval().requires_grad_(False)
problem = ScoringProblem(
    images=preprocess_images(raw_stack().to(DEVICE)),
    pixel_spacing=10.0,
    positions=POINTS.to(DEVICE),
    model=model,
)
with torch.no_grad():
    patches = normalise_patches(reconstruct_patches(ts, problem, problem.positions[::16][:N]))
patches = patches[:, None].contiguous()


def run(dtype):
    x = patches.clone().requires_grad_(True)
    with torch.autocast("mps", dtype=dtype, enabled=dtype is not None):
        score, log_precision = model(x)
    (score.float() * log_precision.detach().float().exp()).sum().backward()
    return score.float().detach(), log_precision.float().detach(), x.grad


results = {}
ref = run(None)
for name, dtype in (("float32", None), ("float16", torch.float16), ("bfloat16", torch.bfloat16)):
    seconds, _ = timed(lambda dtype=dtype: run(dtype), repeats=7, warmup=2)
    s, lp, g = run(dtype)
    cos = torch.nn.functional.cosine_similarity(g.flatten(1), ref[2].flatten(1)).min()
    results[name] = {
        "ms_per_patch": round(1000 * seconds / N, 2),
        "max_score_error": float((s - ref[0]).abs().max()),
        "score_spread": float(ref[0].std()),
        "max_log_precision_error": float((lp - ref[1]).abs().max()),
        "gradient_relative_error": float((g - ref[2]).norm() / ref[2].norm()),
        "gradient_min_cosine": float(cos),
    }
    print(name, json.dumps(results[name]), flush=True)
(OUT / "half_check.json").write_text(json.dumps(results, indent=1))
