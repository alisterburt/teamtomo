"""Steps 2-3: voxelwise + score parity, warpylib vs teamtomo, at downsample 3/2/1."""
import json, time, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch_estimate_tomogram_misalignment import load_pretrained_model
from common import *

torch.manual_seed(0)
MATCHED = dict(weight_mode="warp", sinc2=False)
VARIANTS = {  # name -> (preprocessing, recon kwargs)
    "tt default": ("warp", {}),
    "tt matched": ("warp", MATCHED),
    "tt matched + tt preproc": ("tt", MATCHED),
    "tt default + tt preproc": ("tt", {}),
}
models = {i: load_pretrained_model(i) for i in range(1, 9)}
res = {}
fig, axes = plt.subplots(3, 3, figsize=(15, 13))
for row, d in enumerate((3, 2, 1)):
    imgs, px = downsampled_images(d)
    pre = {"warp": warp_preprocess(imgs), "tt": tt_preprocess(imgs)}
    xyz = position_grid(px)
    wts, tts = warp_tilt_series(imgs, px), tt_tilt_series(px)
    t = time.time(); vw = recon_warp(wts, pre["warp"], xyz, px); tw = time.time() - t
    vols = {}
    times = {}
    for name, (pp, kw) in VARIANTS.items():
        t = time.time()
        vols[name] = recon_tt(tts, pre[pp], xyz, **(kw or {}))
        times[name] = time.time() - t
    iters = [i for i, dd in ITER_DOWNSAMPLE.items() if dd == d]
    r = {"n_patches": len(xyz), "pixel": px, "t_warp_s": tw, "variants": {}}
    with torch.no_grad():
        sw = {i: score(models[i], vw) for i in iters}
        for name, v in vols.items():
            f = fsc(vw, v)
            vr = {"corr_mean": pearson(vw, v).mean().item(), "corr_min": pearson(vw, v).min().item(),
                  "fsc_min": f.min().item(), "t_s": times[name], "scores": {}}
            for i in iters:
                st = score(models[i], v)
                vr["scores"][i] = {
                    "warp_mean": sw[i][2].item(), "tt_mean": st[2].item(),
                    "patch_score_corr": torch.corrcoef(torch.stack([sw[i][0], st[0]]))[0, 1].item() if len(xyz) > 2 else None,
                    "patch_score_maxabsdiff": (sw[i][0] - st[0]).abs().max().item(),
                    "patch_score_spread_warp": sw[i][0].std().item(),
                    "logprec_maxabsdiff": (sw[i][1] - st[1]).abs().max().item(),
                }
            r["variants"][name] = vr
            axes[row, 0].plot(f, label=name)
            axes[row, 1].semilogy(power(v), label=name)
        axes[row, 1].semilogy(power(vw), "k--", label="warpylib")
        i0 = iters[0]
        axes[row, 2].scatter(sw[i0][0], score(models[i0], vols["tt default"])[0], s=10, label="tt default")
        axes[row, 2].scatter(sw[i0][0], score(models[i0], vols["tt matched"])[0], s=10, label="tt matched")
        axes[row, 2].scatter(sw[i0][0], score(models[i0], vols["tt matched + tt preproc"])[0], s=10, label="tt matched + tt preproc")
        lo, hi = sw[i0][0].min().item(), sw[i0][0].max().item()
        axes[row, 2].plot([lo, hi], [lo, hi], "k:")
    axes[row, 0].set(title=f"FSC vs warpylib, downsample {d} ({px:.0f} Å, {len(xyz)} patches)", xlabel="shell", ylim=(0.8, 1.005))
    axes[row, 1].set(title="radial power (normalised patches)", xlabel="shell")
    axes[row, 2].set(title=f"per-patch score, iter{i0}", xlabel="warpylib", ylabel="teamtomo")
    for a in axes[row]: a.legend(fontsize=7)
    res[d] = r
    print(json.dumps({d: r}, indent=1))
fig.tight_layout(); fig.savefig(FIG / "parity.png", dpi=110)
json.dump(res, open(FIG / "parity.json", "w"), indent=1)
