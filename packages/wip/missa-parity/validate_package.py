"""Validate torch-minimize-learned-misalignment.

A. package preprocessing / objective == warpylib path (bit level)
B. gauge-aware synthetic recovery: perturb 00254's Warp alignment with known
   per-tilt shifts, run PRETRAINED_SCHEDULE steps 1-4 (translations only),
   report the 3D-gauge-free RMS error vs the Warp alignment after each step.
"""
import json, sys, time, torch
from torch_estimate_tomogram_misalignment import load_pretrained_model
import torch_minimize_learned_misalignment as tmlm
from torch_minimize_learned_misalignment import PRETRAINED_SCHEDULE, ScoringProblem, alignment_error
from common import *

part = sys.argv[1] if len(sys.argv) > 1 else "AB"
out = {}
models = {i: load_pretrained_model(i) for i in range(1, 5)}
raw = raw_stack()

if "A" in part:
    for d, it in ((3, 1), (2, 2), (1, 3)):
        wimg, px = downsampled_images(d)
        pimg = tmlm.fourier_downsample(tmlm.crop_for_downsampling(raw, d), d)
        pre_w = warp_preprocess(wimg)
        pre_p = tmlm.preprocess_images(pimg)
        xyz = position_grid(px)
        ts = tt_tilt_series(px)
        prob = ScoringProblem(pre_p, px, xyz_to_tt_zyx(xyz), models[it])
        with torch.no_grad():
            loss_pkg = tmlm.evaluate(ts, prob, backward=False)
            loss_warp = score(models[it], recon_warp(warp_tilt_series(wimg, px), pre_w, xyz, px))[2].item()
        out[f"A_d{d}"] = {"img_maxabs": (pimg - wimg).abs().max().item(),
                          "preproc_maxabs": (pre_p - pre_w).abs().max().item(),
                          "loss_pkg": loss_pkg, "loss_warpylib": loss_warp}
        print("A", d, out[f"A_d{d}"], flush=True)

if "B" in part:
    ref = tt_tilt_series(10.0)
    z = int(ref.tilt_angles.abs().argmin())
    for sigma in [0.0, 20.0, 60.0]:
        ts = ref.copy()
        dlt = per_tilt_shifts(len(ref.tilt_angles), sigma, seed=3); dlt[z] = 0
        apply_shifts_tt(ts, dlt)
        e0 = alignment_error(ts, ref)[0].item()
        rec = {"start_rms_A": e0, "steps": []}
        print(f"B sigma={sigma}: start gauge-free RMS {e0:.2f} Å", flush=True)
        t0 = time.time()
        def cb(i, step, t, losses):
            e = alignment_error(t, ref)[0].item()
            rec["steps"].append({"step": i + 1, "mode": str(step.mode), "rms_A": e,
                                 "loss_first": losses[0], "loss_last": losses[-1], "n_evals": len(losses),
                                 "t_min": (time.time() - t0) / 60})
            print(f"  step {i+1} {step.mode}: RMS {e:.2f} Å, loss {losses[0]:.3f} -> {losses[-1]:.3f} ({len(losses)} evals, {(time.time()-t0)/60:.1f} min)", flush=True)
        tmlm.minimize_learned_misalignment(ts, raw, sample_thickness=VOLUME_Z,
                                           schedule=PRETRAINED_SCHEDULE[:4], models=models, callback=cb)
        out[f"B_sigma{sigma:g}"] = rec
        json.dump(out, open(FIG / f"validate_{part}.json", "w"), indent=1)
json.dump(out, open(FIG / f"validate_{part}.json", "w"), indent=1)
