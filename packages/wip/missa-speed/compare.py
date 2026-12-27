"""Gauge-free distance of each run from a baseline run, per step, and timings.

usage: python compare.py BASELINE RUN [RUN ...]
"""

import sys

import torch
from common import OUT, field_error, rebuild, start_alignment

ang = start_alignment().tilt_angles
steep = ang < 56  # all but the +57° and +60° tilts, as in the README
base = torch.load(OUT / f"run_{sys.argv[1]}.pt", weights_only=False)["states"]
for name in sys.argv[2:]:
    run = torch.load(OUT / f"run_{name}.pt", weights_only=False)["states"]
    total = sum(s["seconds"] for s in run[1:])
    base_total = sum(s["seconds"] for s in base[1 : len(run)])
    print(f"{name}: {total:.0f} s vs {base_total:.0f} s over steps 1-{len(run) - 1}")
    for b, r in zip(base[1:], run[1:], strict=False):
        all_tilts = field_error(rebuild(r), rebuild(b))[0]
        kept = field_error(rebuild(r), rebuild(b), keep=steep)[0]
        print(
            f"  step {r['step']}: {all_tilts:5.2f} Å all tilts, {kept:5.2f} Å without "
            f"steepest; evals {len(r['losses'])} vs {len(b['losses'])}; "
            f"{r['seconds']:.0f} vs {b['seconds']:.0f} s"
        )
