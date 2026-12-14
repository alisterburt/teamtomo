"""Step 4b: gradients reach tilt-series shifts through the teamtomo path, and
one MissAlignment-style LBFGS step on global per-tilt shifts lowers the score.

Setup: downsample 3 (30 Å, iter1, 9 patches) and downsample 1 (10 Å, iter3,
central 16 patches). Start = true alignment + random per-tilt shifts
(sigma 2 px, zero tilt fixed). Parameters = per-tilt (dy, dx) Å added to the
alignment, as in optimize_global (setting 'global'). The closure copies
optimize_global's: precision detached, backward on sum(score*precision),
returns sum(s p)/sum(p).
"""
import json, time, torch
from torch_estimate_tomogram_misalignment import load_pretrained_model
from common import *

MATCHED = dict(weight_mode="warp", sinc2=False)
res = {}
for d, it, npatch in [(3, 1, None), (1, 3, 16)]:
    imgs, px = downsampled_images(d)
    pre = warp_preprocess(imgs)
    xyz = position_grid(px)
    if npatch:  # central z layer, central 4x4
        c = volume_dims_physical() / 2
        xyz = xyz[(xyz - c)[:, :2].abs().max(1).values.argsort()[:npatch]]
    model = load_pretrained_model(it)
    tts0 = tt_tilt_series(px)
    n = len(tts0.tilt_angles)
    z = tts0.tilt_angles.abs().argmin()
    true_err = per_tilt_shifts(n, 2 * px, seed=7); true_err[z] = 0  # (dx, dy) Å

    def make(recon):
        if recon == "tt":
            ts = tt_tilt_series(px); apply_shifts_tt(ts, true_err)
            base = ts.sample_translations.clone()  # (y, x)
            def f(delta_xy):
                ts.sample_translations = base + delta_xy.flip(-1)
                return recon_tt(ts, pre, xyz, **MATCHED)
        else:
            ts = warp_tilt_series(imgs, px); apply_shifts_warp(ts, true_err)
            bx, by = ts.tilt_axis_offset_x.clone(), ts.tilt_axis_offset_y.clone()
            def f(delta_xy):
                ts.tilt_axis_offset_x = bx + delta_xy[:, 0]
                ts.tilt_axis_offset_y = by + delta_xy[:, 1]
                return recon_warp(ts, pre, xyz, px)
        return f

    r = {"downsample": d, "iter": it, "n_patches": len(xyz)}
    grads = {}
    for recon in ("tt", "warp"):
        f = make(recon)
        delta = torch.zeros(n, 2, requires_grad=True)
        s, lp, _ = score(model, f(delta))
        p = lp.exp().detach()
        (s * p).sum().backward()
        g = delta.grad.clone()
        grads[recon] = g
        # finite-difference check of the directional derivative along g
        with torch.no_grad():
            u = g / g.norm()
            eps = 0.5  # Å
            fp = score(model, f(u * eps))[0]; fm = score(model, f(-u * eps))[0]
            fd = ((fp - fm) * p).sum() / (2 * eps)
        r[f"{recon}_grad_norm"] = g.norm().item()
        r[f"{recon}_grad_zero_tilt"] = g[z].norm().item()
        r[f"{recon}_dirderiv_autograd"] = g.norm().item()
        r[f"{recon}_dirderiv_fd"] = fd.item()
        # true-error direction: the descent direction should point at -true_err
        r[f"{recon}_cos(-grad, -true_err)"] = torch.nn.functional.cosine_similarity((-g).flatten(), (-true_err).flatten(), 0).item()
    r["cos(grad_tt, grad_warp)"] = torch.nn.functional.cosine_similarity(grads["tt"].flatten(), grads["warp"].flatten(), 0).item()

    for recon in ("tt", "warp"):
        f = make(recon)
        delta = torch.zeros(n, 2, requires_grad=True)
        opt = torch.optim.LBFGS([delta], line_search_fn="strong_wolfe")
        losses = []
        def closure():
            opt.zero_grad()
            s, lp, _ = score(model, f(delta))
            p = lp.exp().detach()
            (s * p).sum().backward()
            L = ((s * p).sum() / p.sum()).item()
            losses.append(L)
            return L
        t = time.time()
        opt.step(closure)
        with torch.no_grad():
            final = score(model, f(delta))[2].item()
            resid = (true_err + delta.detach())
            resid = resid - resid[z]
        r[f"{recon}_lbfgs"] = {
            "loss_start": losses[0], "loss_end": final, "n_evals": len(losses), "t_s": time.time() - t,
            "rms_shift_err_start_A": true_err.norm(dim=1).pow(2).mean().sqrt().item(),
            "rms_shift_err_end_A": resid.norm(dim=1).pow(2).mean().sqrt().item(),
        }
        print(recon, d, r[f"{recon}_lbfgs"], flush=True)
    res[f"d{d}_iter{it}"] = r
    print(json.dumps(r, indent=1), flush=True)
json.dump(res, open(FIG / "grad.json", "w"), indent=1)
