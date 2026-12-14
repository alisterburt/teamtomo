"""Synthetic recovery through the full pretrained schedule (steps 1-8).

Same setup as validate_package.py part B (00254, per-tilt shifts, seed 3, zero
tilt fixed), but run to the end, including the 3x3 movement-grid steps 5-8.

Recovery is measured against the sigma=0 run (the unperturbed start refined by
the same schedule), not against the starting alignment: the sigma=0 run shows
the starting alignment is not this objective's optimum.

Error metric: project every patch centre through both alignments (global
translations + movement grid), take the 2D difference per tilt, remove the
projection of the best single 3D sample shift (least squares, the gauge), and
report the RMS residual in Å.

usage: python validate_grid.py [run|compare] [sigma ...]
"""
import json, sys, time, torch
from torch_estimate_tomogram_misalignment import load_pretrained_model
import torch_minimize_learned_misalignment as tmlm
from torch_minimize_learned_misalignment import PRETRAINED_SCHEDULE, MovementGrid, patch_positions
from common import *

mode = sys.argv[1] if len(sys.argv) > 1 else "run"
sigmas = [float(s) for s in sys.argv[2:]] or [0.0, 20.0]
raw = raw_stack()
ref = tt_tilt_series(10.0)
h, w = raw.shape[-2:]
IMAGE_SHAPE = (h * 10.0, w * 10.0)
POINTS = patch_positions((VOLUME_Z, *IMAGE_SHAPE), 10.0, PATCH, OVERLAP)


def state_path(sigma):
    return FIG / f"validate_C_sigma{sigma:g}.pt"


def rebuild(state):
    ts = ref.copy()
    ts.sample_translations = state["translations"].clone()
    if state["nodes"] is not None:
        ts.local_shifts_2d = MovementGrid(state["nodes"].clone(), IMAGE_SHAPE)
    return ts


def field_error(a, b):
    """Gauge-free RMS (Å) of the projected-position difference, and per tilt."""
    with torch.no_grad():
        diff = (a.project_points(POINTS) - b.project_points(POINTS)).double()  # (p, t, 2)
    p = b.projection_matrices[:, 1:3, :3].detach().double()  # (t, 2, 3)
    A = p.expand(diff.shape[0], -1, -1, -1).reshape(-1, 3)
    shift = torch.linalg.lstsq(A, diff.reshape(-1, 1)).solution
    res = (diff.reshape(-1, 1) - A @ shift).reshape(diff.shape)
    per_tilt = res.pow(2).sum(-1).mean(0).sqrt()
    return res.pow(2).sum(-1).mean().sqrt().item(), per_tilt


if mode == "run":
    models = {i: load_pretrained_model(i) for i in range(1, 9)}
    z = int(ref.tilt_angles.abs().argmin())
    for sigma in sigmas:
        ts = ref.copy()
        dlt = per_tilt_shifts(len(ref.tilt_angles), sigma, seed=3); dlt[z] = 0
        apply_shifts_tt(ts, dlt)
        states = [{"step": 0, "translations": ts.sample_translations.detach().clone(), "nodes": None,
                   "losses": [], "t_min": 0.0}]
        print(f"C sigma={sigma}: start, vs Warp {field_error(ts, ref)[0]:.2f} Å", flush=True)
        t0 = time.time()

        def cb(i, step, t, losses):
            g = t.local_shifts_2d
            states.append({"step": i + 1, "mode": str(step.mode),
                           "translations": t.sample_translations.detach().clone(),
                           "nodes": g.nodes.detach().clone() if isinstance(g, MovementGrid) else None,
                           "losses": losses, "t_min": (time.time() - t0) / 60})
            torch.save(states, state_path(sigma))
            print(f"  step {i+1} {step.mode}: vs Warp {field_error(rebuild(states[-1]), ref)[0]:.2f} Å, "
                  f"loss {losses[0]:.3f} -> {losses[-1]:.3f} ({len(losses)} evals, "
                  f"{(time.time()-t0)/60:.1f} min)", flush=True)

        tmlm.minimize_learned_misalignment(ts, raw, sample_thickness=VOLUME_Z,
                                           schedule=PRETRAINED_SCHEDULE, models=models, callback=cb)

if mode in ("run", "compare"):
    base = torch.load(state_path(0.0), weights_only=False)
    out = {}
    for sigma in sigmas:
        if sigma == 0.0:
            continue
        run = torch.load(state_path(sigma), weights_only=False)
        rows = []
        for s in run:
            ts = rebuild(s)
            rows.append({"step": s["step"],
                         "vs_sigma0_final_A": field_error(ts, rebuild(base[-1]))[0],
                         "vs_sigma0_same_step_A": field_error(ts, rebuild(base[min(s["step"], len(base) - 1)]))[0],
                         "vs_warp_A": field_error(ts, ref)[0]})
            print(f"sigma={sigma:g} step {s['step']}: vs sigma0 final {rows[-1]['vs_sigma0_final_A']:.2f} Å, "
                  f"vs sigma0 same step {rows[-1]['vs_sigma0_same_step_A']:.2f} Å, "
                  f"vs Warp {rows[-1]['vs_warp_A']:.2f} Å", flush=True)
        out[f"sigma{sigma:g}"] = rows
    out["sigma0_drift_vs_warp_A"] = [field_error(rebuild(s), ref)[0] for s in base]
    json.dump(out, open(FIG / "validate_C.json", "w"), indent=1)
