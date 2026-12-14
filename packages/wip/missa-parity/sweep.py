"""Step 4: mean score vs known misalignment magnitude, both reconstructors.

Perturbations (Å, applied identically to both geometries; zero tilt left fixed):
- 'shifts': random per-tilt (dx, dy) ~ N(0, sigma)
- 'grid3x3': random 3x3 GridMovementX/Y node values ~ N(0, sigma) per tilt
"""
import json, time, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch_estimate_tomogram_misalignment import load_pretrained_model
from common import *

SIGMAS = [0, 5, 10, 20, 40, 80, 160]
SEEDS = [0, 1]
RECONS = ["warpylib", "tt default", "tt matched", "tt matched + tt preproc"]
PLAN = {  # perturbation -> {downsample: iterations scored}
    "shifts": {3: [1], 2: [2], 1: [3, 4, 5, 8]},
    "grid3x3": {1: [3, 5, 6, 7, 8]},
}
models = {i: load_pretrained_model(i) for i in range(1, 9)}
out = {}
for pert, plan in PLAN.items():
    for d, iters in plan.items():
        imgs, px = downsampled_images(d)
        pre = {"warp": warp_preprocess(imgs), "tt": tt_preprocess(imgs)}
        xyz = position_grid(px)
        zero = None
        for sigma in SIGMAS:
            for seed in SEEDS:
                if sigma == 0 and seed > 0:
                    continue
                t = time.time()
                wts, tts = warp_tilt_series(imgs, px), tt_tilt_series(px)
                n = len(tts.tilt_angles)
                z = tts.tilt_angles.abs().argmin()
                if pert == "shifts":
                    dlt = per_tilt_shifts(n, sigma, seed); dlt[z] = 0
                    apply_shifts_warp(wts, dlt); apply_shifts_tt(tts, dlt)
                else:
                    gx, gy = grid_nodes(n, sigma, seed); gx[z] = 0; gy[z] = 0
                    apply_grid_warp(wts, gx, gy); apply_grid_tt(tts, gx, gy)
                vols = {
                    "warpylib": recon_warp(wts, pre["warp"], xyz, px),
                    "tt default": recon_tt(tts, pre["warp"], xyz),
                    "tt matched": recon_tt(tts, pre["warp"], xyz, weight_mode="warp", sinc2=False),
                    "tt matched + tt preproc": recon_tt(tts, pre["tt"], xyz, weight_mode="warp", sinc2=False),
                }
                with torch.no_grad():
                    for i in iters:
                        for r, v in vols.items():
                            out.setdefault(f"{pert}|{i}|{r}", {}).setdefault(sigma, []).append(score(models[i], v)[2].item())
                print(pert, d, sigma, seed, f"{time.time()-t:.1f}s", {r: round(out[f'{pert}|{iters[0]}|{r}'][sigma][-1], 3) for r in RECONS}, flush=True)
json.dump(out, open(FIG / "sweep.json", "w"), indent=1)

for pert, plan in PLAN.items():
    iters = [i for its in plan.values() for i in its]
    fig, axes = plt.subplots(1, len(iters), figsize=(4 * len(iters), 3.6), squeeze=False)
    for ax, i in zip(axes[0], iters):
        for r, style in zip(RECONS, ["k-o", "C0--s", "C1-^", "C2:v"]):
            m = out[f"{pert}|{i}|{r}"]
            xs = [s for s in SIGMAS]
            ys = [sum(m[s]) / len(m[s]) for s in xs]
            ax.plot([max(x, 2.5) for x in xs], ys, style, label=r, ms=4)
        ax.set(xscale="log", title=f"iter{i} (downsample {ITER_DOWNSAMPLE[i]})", xlabel=f"{pert} sigma (Å; 0 plotted at 2.5)", ylabel="precision-weighted mean score")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"MissAlignment score vs known misalignment ({pert}), EMPIAR-10499 TS 00254")
    fig.tight_layout(); fig.savefig(FIG / f"sweep_{pert}.png", dpi=110)
