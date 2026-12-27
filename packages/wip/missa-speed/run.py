"""Run the full pretrained schedule on 00254 (MPS) with one set of options.

Saves every step's alignment, losses and wall time to results/run_<name>.pt.
usage: python run.py NAME [--precision-kept F] [--max-eval N]
                          [--tolerance-change T] [--tilts-per-round K] [--chunk N]
"""

import argparse
import time

import torch
from common import DEVICE, OUT, SAMPLE_THICKNESS, raw_stack, start_alignment
from torch_estimate_tomogram_misalignment import load_pretrained_model
from torch_tsa_minimize_learned_misalignment import (
    MovementGrid,
    minimize_learned_misalignment,
)

parser = argparse.ArgumentParser()
parser.add_argument("name")
parser.add_argument("--precision-kept", type=float, default=1.0)
parser.add_argument("--max-eval", type=int)
parser.add_argument("--tolerance-change", type=float)
parser.add_argument("--tilts-per-round", type=int, default=1)
parser.add_argument("--chunk", type=int, default=8)
args = parser.parse_args()
lbfgs = {}
if args.max_eval:
    lbfgs["max_eval"] = args.max_eval
if args.tolerance_change:
    lbfgs["tolerance_change"] = args.tolerance_change

models = {i: load_pretrained_model(i) for i in range(1, 9)}
ts = start_alignment()
states = [{"step": 0, "translations": ts.sample_translations.clone(), "nodes": None}]
t0 = time.perf_counter()
last = [t0]


def callback(i, step, t, losses):
    torch.mps.synchronize()
    now = time.perf_counter()
    grid = t.local_shifts_2d
    states.append(
        {
            "step": i + 1,
            "mode": str(step.mode),
            "losses": losses,
            "seconds": now - last[0],
            "translations": t.sample_translations.detach().cpu().clone(),
            "nodes": grid.nodes.detach().cpu().clone()
            if isinstance(grid, MovementGrid)
            else None,
        }
    )
    last[0] = now
    torch.save({"args": vars(args), "states": states}, OUT / f"run_{args.name}.pt")
    print(
        f"{args.name} step {i + 1} {step.mode}: {len(losses)} evals, "
        f"loss {losses[0]:.3f} -> {losses[-1]:.3f}, {now - states[-1]['seconds'] - t0:.0f}"
        f"+{states[-1]['seconds']:.0f} s",
        flush=True,
    )


minimize_learned_misalignment(
    ts,
    raw_stack().to(DEVICE),
    SAMPLE_THICKNESS,
    models=models,
    device=DEVICE,
    chunk_size=args.chunk,
    precision_kept=args.precision_kept,
    lbfgs_options=lbfgs or None,
    anchoring_tilts_per_round=args.tilts_per_round,
    callback=callback,
)
print(f"{args.name}: total {time.perf_counter() - t0:.0f} s", flush=True)
