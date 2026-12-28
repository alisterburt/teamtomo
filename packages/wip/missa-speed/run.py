"""Run the pretrained schedule on 00254 (MPS) with one set of options.

Saves every step's alignment, losses and wall time to results/run_<name>.pt.
usage: python run.py NAME [--steps A-B] [--precision-kept F] [--max-eval N]
                          [--tolerance-change T] [--tilts-per-round K] [--chunk N]
                          [--min-sample-fraction F]

--steps 1-4 then --steps 5-8 runs the schedule in two shorter pieces: the
second continues the saved run NAME from its step 4. No movement grid exists
before step 5, so the translations are all that carries over.
"""

import argparse
import time

import torch
from common import DEVICE, OUT, SAMPLE_THICKNESS, raw_stack, start_alignment
from torch_estimate_tomogram_misalignment import load_pretrained_model
from torch_tsa_minimize_learned_misalignment import (
    PRETRAINED_SCHEDULE,
    MovementGrid,
    minimize_learned_misalignment,
)

parser = argparse.ArgumentParser()
parser.add_argument("name")
parser.add_argument("--steps", default="1-8")
parser.add_argument("--precision-kept", type=float, default=1.0)
parser.add_argument("--max-eval", type=int)
parser.add_argument("--tolerance-change", type=float)
parser.add_argument("--tilts-per-round", type=int, default=1)
parser.add_argument("--chunk", type=int, default=8)
parser.add_argument("--min-sample-fraction", type=float, help="use results/sample_mask.pt")
args = parser.parse_args()
lbfgs = {}
if args.max_eval:
    lbfgs["max_eval"] = args.max_eval
if args.tolerance_change:
    lbfgs["tolerance_change"] = args.tolerance_change

first, last_step = (int(v) for v in args.steps.split("-"))
if first not in (1, 5):
    raise SystemExit("--steps must start at 1 or 5")
schedule = PRETRAINED_SCHEDULE[first - 1 : last_step]
path = OUT / f"run_{args.name}.pt"
ts = start_alignment()
states = [{"step": 0, "translations": ts.sample_translations.clone(), "nodes": None}]
if first == 5:
    states = torch.load(path, weights_only=False)["states"][:5]
    if len(states) != 5:
        raise SystemExit(f"run {args.name} has no step 4 to continue from")
    ts.sample_translations = states[-1]["translations"].clone()
mask = None
if args.min_sample_fraction is not None:
    mask = torch.load(OUT / "sample_mask.pt")["sample"].to(DEVICE)
models = {s.iteration: load_pretrained_model(s.iteration) for s in schedule}
t0 = time.perf_counter()
last = [t0]


def callback(i, step, t, losses):
    torch.mps.synchronize()
    now = time.perf_counter()
    grid = t.local_shifts_2d
    nodes = grid.nodes.detach().cpu().clone() if isinstance(grid, MovementGrid) else None
    states.append(
        {
            "step": i + first,
            "mode": str(step.mode),
            "losses": losses,
            "seconds": now - last[0],
            "translations": t.sample_translations.detach().cpu().clone(),
            "nodes": nodes,
        }
    )
    last[0] = now
    torch.save({"args": vars(args), "states": states}, path)
    print(
        f"{args.name} step {i + first} {step.mode}: {len(losses)} evals, "
        f"loss {losses[0]:.3f} -> {losses[-1]:.3f}, {states[-1]['seconds']:.0f} s",
        flush=True,
    )


minimize_learned_misalignment(
    ts,
    raw_stack().to(DEVICE),
    SAMPLE_THICKNESS,
    schedule=schedule,
    models=models,
    device=DEVICE,
    chunk_size=args.chunk,
    precision_kept=args.precision_kept,
    lbfgs_options=lbfgs or None,
    anchoring_tilts_per_round=args.tilts_per_round,
    sample_mask=mask,
    min_sample_fraction=args.min_sample_fraction or 0.1,
    callback=callback,
)
print(f"{args.name} steps {args.steps}: {time.perf_counter() - t0:.0f} s", flush=True)
