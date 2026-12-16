"""Upstream MissAlignment vs the port: schedule steps 1-2 (anchoring), sigma=0.

Upstream's own optimize_shifts / run_iterative_anchoring / generate_position_grid
are executed unmodified from the checkout in $MISSA_SRC. Only the package
__init__ files (which import Lightning and the CLI) and the Lightning model
wrapper are stubbed; the wrapper holds the same pretrained weights the port uses.

usage:
  upstream_anchoring.py run upstream         upstream code + upstream preprocessing
  upstream_anchoring.py run upstream_lstsq   upstream code + the port's images
  upstream_anchoring.py run port             the port, same per-round trace
  upstream_anchoring.py compare
"""
import json, os, sys, time, types
from pathlib import Path
import torch
from torch_estimate_tomogram_misalignment import load_pretrained_model
import torch_minimize_learned_misalignment as tmlm
from torch_minimize_learned_misalignment import PRETRAINED_SCHEDULE, ScoringProblem, _optimize
from common import *

SRC = Path(os.environ.get("MISSA_SRC", Path.home() / "Programming/missa-spike/untrusted/miss-alignment/src")) / "miss_alignment"
if "MISSA_THREADS" in os.environ:
    torch.set_num_threads(int(os.environ["MISSA_THREADS"]))


class Model(torch.nn.Module):
    """The part of upstream's LightningModule the alignment loop uses."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)

    def freeze(self):
        self.requires_grad_(False)


def import_upstream():
    for name in ("", ".alignment", ".data", ".models"):
        m = types.ModuleType("miss_alignment" + name)
        m.__path__ = [str(SRC / name[1:])]
        sys.modules[m.__name__] = m
    sys.modules["miss_alignment.models"].MissAlignment = Model
    sys.modules["miss_alignment.data"].MissAlignmentDataModule = None
    from miss_alignment.alignment import optimize_global, optimize_iterative, tilt_series
    return optimize_global, optimize_iterative, tilt_series


def path(name):
    return FIG / f"upstream_{name}.pt"


def tracer(name, optimize, get):
    """Wrap an optimiser call; record start/end translations and all losses."""
    rounds = []

    def fn(ts):
        start, t0 = get(ts), time.time()
        ts, losses = optimize(ts)
        rounds.append({"start": start, "end": get(ts), "losses": losses})
        print(f"{name}   round {len(rounds)}: {losses[0]:.4f} -> {losses[-1]:.4f} "
              f"({len(losses)} evals, {time.time()-t0:.0f} s)", flush=True)
        return ts, losses

    return fn, rounds


def run(name, resume=False):
    raw, out = raw_stack(), {}
    if resume:  # continue from the saved steps
        out = torch.load(path(name), weights_only=False)
    if name == "port":
        ts = tt_tilt_series(10.0)
        get = lambda t: t.sample_translations.detach().clone()
    else:
        og, oi, ots = import_upstream()
        ts = None
        get = lambda t: torch.stack([t.tilt_axis_offset_y, t.tilt_axis_offset_x], -1).detach().cpu().clone()
    prev = out[max(out)]["final"] if out else None  # (y, x)
    if name == "port" and prev is not None:
        ts.sample_translations = prev.clone()
    for step in PRETRAINED_SCHEDULE[:2]:
        if step.iteration in out:
            continue
        net, d = load_pretrained_model(step.iteration), step.downsample
        wimg, px = downsampled_images(d)
        port_images = tmlm.preprocess_images(tmlm.fourier_downsample(tmlm.crop_for_downsampling(raw, d), d))
        if name == "port":
            pos = tmlm.patch_positions((VOLUME_Z, CROP_HW[0] * 10.0, CROP_HW[1] * 10.0), px, PATCH, OVERLAP)
            problem = ScoringProblem(port_images, px, pos, net)
            fn, rounds = tracer(name, lambda t: _optimize.optimize_global(t, problem), get)
            ts, losses = _optimize.run_anchoring(ts, fn)
        else:
            images = warp_preprocess(wimg) if name == "upstream" else port_images
            new = warp_tilt_series(wimg, px)
            if prev is not None:
                new.tilt_axis_offset_y = prev[:, 0].clone()
                new.tilt_axis_offset_x = prev[:, 1].clone()
            ts = new
            pos = ots.generate_position_grid(ts.volume_dimensions_physical, px, PATCH, OVERLAP)
            model = Model(net)
            # optimize_shifts_iterative's own closure, plus the trace
            fn, rounds = tracer(name, lambda t: og.optimize_shifts(
                model=model, tilt_series=t, images=images, pixel_size=px, positions=pos,
                setting="global", patch_size=PATCH, batch_size=16, apply_ctf=False, device="cpu"), get)
            ts, losses = oi.run_iterative_anchoring(ts, fn, 0.5)
        out[step.iteration] = {"final": get(ts), "losses": losses, "rounds": rounds, "n_positions": len(pos),
                               "positions_zyx": pos if name == "port" else xyz_to_tt_zyx(pos)}
        prev = out[step.iteration]["final"]
        torch.save(out, path(name))
        print(f"{name} step {step.iteration} done: {losses[0]:.4f} -> {losses[-1]:.4f}", flush=True)


if __name__ == "__main__" and sys.argv[1] == "run":
    run(sys.argv[2], resume="resume" in sys.argv[3:])


def compare():
    ref = tt_tilt_series(10.0)
    runs = {n: torch.load(path(n), weights_only=False) for n in ("upstream", "upstream_lstsq", "port")}
    saved = torch.load(FIG / "validate_C_sigma0.pt", weights_only=False)
    steps = [k for k in (1, 2) if all(k in r for r in runs.values())]
    final = {n: {k: r[k]["final"] for k in steps} for n, r in runs.items()}
    final["port_saved"] = {k: saved[k]["translations"] for k in steps}
    start = ref.sample_translations.clone()
    ang = ref.tilt_angles
    central, high = ang.abs() <= 20, ang.abs() > 40
    hi = int(ang.argmax())

    def err(a, b):
        ta, tb = ref.copy(), ref.copy()
        ta.sample_translations, tb.sample_translations = a.clone(), b.clone()
        rms, pt = tmlm.alignment_error(ta, tb)
        m = lambda s: pt[s].pow(2).mean().sqrt().item()
        return {"rms": rms.item(), "central": m(central), "high": m(high), "max_tilt": pt[hi].item(),
                "raw_rms": (a - b).norm(dim=-1).pow(2).mean().sqrt().item()}

    out = {"tilt_angle_max": ang[hi].item()}
    for k in steps:
        pairs = [(n, "start") for n in final] + [("port", "upstream"), ("port_saved", "upstream"),
                 ("upstream_lstsq", "upstream"), ("port_saved", "port")]
        for a, b in pairs:
            e = out[f"step{k} {a} vs {b}"] = err(final[a][k], start if b == "start" else final[b][k])
            print(f"step{k} {a:>14s} vs {b:<9s}", "  ".join(f"{q} {v:6.2f}" for q, v in e.items()), flush=True)
    for k in steps:
        print(f"step{k} per round: last loss (upstream, lstsq, port), then end-state RMS port-upstream, lstsq-upstream")
        R = {n: runs[n][k]["rounds"] for n in runs}
        out[f"step{k}_rounds"] = []
        for i, (u, l, p) in enumerate(zip(R["upstream"], R["upstream_lstsq"], R["port"])):
            row = {"loss": [x["losses"][-1] for x in (u, l, p)], "first": [x["losses"][0] for x in (u, l, p)],
                   "port_rms": err(p["end"], u["end"])["rms"], "lstsq_rms": err(l["end"], u["end"])["rms"]}
            out[f"step{k}_rounds"].append(row)
            print(f"  {i+1:2d}", " ".join(f"{v:8.4f}" for v in row["loss"]), f"| {row['port_rms']:6.2f} {row['lstsq_rms']:6.2f}")
        u, p = final["upstream"][k], final["port"][k]
        print("  per tilt: angle, move of upstream (y, x), move of port (y, x) [Å]")
        for i in ang.argsort().tolist():
            print(f"  {ang[i]:6.1f}", *(f"{v:8.1f}" for v in [*(u[i] - start[i]).tolist(), *(p[i] - start[i]).tolist()]))
    json.dump(out, open(FIG / "upstream_anchoring.json", "w"), indent=1)


if __name__ == "__main__" and sys.argv[1] == "compare":
    compare()
