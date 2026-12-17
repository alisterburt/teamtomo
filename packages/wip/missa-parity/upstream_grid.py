"""Upstream vs port on schedule step 5 (3x3 movement grid), sigma=0.

Both start from the port's saved step 4 translations with a zero grid. The port's
result is the saved step 5 of validate_grid.py; only upstream's unmodified
optimize_shifts(setting=(3, 3)) is run here.

usage: upstream_grid.py check | run | compare
"""
import json, sys, time
import torch
sys.argv, mode = [sys.argv[0], ""], sys.argv[1]  # upstream_anchoring/common look at argv
from upstream_anchoring import *

STEP, OUT = 5, FIG / "upstream_step5.pt"
saved = torch.load(FIG / "validate_C_sigma0.pt", weights_only=False)
saved = {s["step"]: s for s in saved}
SHAPE = (CROP_HW[0] * 10.0, CROP_HW[1] * 10.0)
ref = tt_tilt_series(10.0)
POINTS = tmlm.patch_positions((VOLUME_Z, *SHAPE), 10.0, PATCH, OVERLAP)
XYZ = POINTS.flip(-1) + volume_dims_physical() / 2
start_t = saved[STEP - 1]["translations"]
assert saved[STEP - 1]["nodes"] is None


def port_series(translations, nodes=None):
    ts = ref.copy()
    ts.sample_translations = translations.clone()
    if nodes is not None:
        ts.local_shifts_2d = tmlm.MovementGrid(nodes.clone(), SHAPE)
    return ts


def upstream_series(images, translations, nodes=None):
    ts = warp_tilt_series(images, 10.0)
    ts.tilt_axis_offset_y, ts.tilt_axis_offset_x = translations[:, 0].clone(), translations[:, 1].clone()
    if nodes is not None:
        apply_grid_warp(ts, nodes[:, 0], nodes[:, 1])
    return ts


def upstream_nodes(ts):
    g = [getattr(ts, f"grid_movement_{a}") for a in "xy"]
    return torch.stack([v.values.detach().cpu().reshape(-1, 3, 3) for v in g], 1).clone()


def upstream_points(ts):
    """(p, t, 2) (y, x) Å relative to the image centre."""
    with torch.no_grad():
        p = ts.get_position_in_all_tilts_single(XYZ)[..., :2]
    return (p - image_dims_physical() / 2).flip(-1)


def residual(diff, keep):
    """Remove one 3D sample shift (fitted on the kept tilts) -> rms, per tilt."""
    A = ref.projection_matrices[keep, 1:3, :3].double()
    d = diff[:, keep].double()
    A_ = A.expand(len(d), -1, -1, -1).reshape(-1, 3)
    r = (d.reshape(-1, 1) - A_ @ torch.linalg.lstsq(A_, d.reshape(-1, 1)).solution).reshape(d.shape)
    return r.pow(2).sum(-1).mean().sqrt().item(), r.pow(2).sum(-1).mean(0).sqrt()


def points(translations, nodes=None):
    with torch.no_grad():
        return port_series(translations, nodes).project_points(POINTS)


if mode == "check":
    images, _ = downsampled_images(1)
    print("patches", len(POINTS), "tilts", len(ref.tilt_angles))
    rand = torch.stack(grid_nodes(len(ref.tilt_angles), 10.0, 0), 1)
    for name, nodes in (("no grid", None), ("random 10 A grid", rand), ("port step 5 grid", saved[STEP]["nodes"])):
        d = upstream_points(upstream_series(images, start_t, nodes)) - points(start_t, nodes)
        print(f"{name}: position difference max {d.abs().max():.4f} A, rms {d.pow(2).sum(-1).mean().sqrt():.4f} A", flush=True)

if mode == "run":
    og, oi, ots = import_upstream()
    images, px = downsampled_images(1)
    ts = upstream_series(images, start_t)
    pos = ots.generate_position_grid(ts.volume_dimensions_physical, px, PATCH, OVERLAP)
    assert torch.allclose(*(q[torch.tensor(sorted(range(len(q)), key=lambda i: q[i].tolist()))] for q in (pos, XYZ)), atol=1e-2)
    t0, n = time.time(), [0]
    model = Model(load_pretrained_model(STEP))

    def tick(*_):
        n[0] += 1
        if n[0] % (len(pos) // 16) == 0:
            print(f"  eval {n[0] // (len(pos) // 16)} scored, {time.time() - t0:.0f} s", flush=True)

    model.register_forward_hook(tick)
    ts, losses = og.optimize_shifts(
        model=model, tilt_series=ts, images=warp_preprocess(images), pixel_size=px, positions=pos,
        setting=(3, 3), patch_size=PATCH, batch_size=16, apply_ctf=False, device="cpu")
    torch.save({"nodes": upstream_nodes(ts), "losses": losses, "s": time.time() - t0,
                "translations": torch.stack([ts.tilt_axis_offset_y, ts.tilt_axis_offset_x], -1),
                "points": upstream_points(ts)}, OUT)
    print(f"upstream step {STEP}: {losses[0]:.4f} -> {losses[-1]:.4f}, {len(losses)} evals, {time.time() - t0:.0f} s")

if mode == "compare":
    u, p, ang = torch.load(OUT, weights_only=False), saved[STEP], ref.tilt_angles
    assert torch.allclose(u["translations"], start_t) and torch.allclose(p["translations"], start_t)
    P0, P, U = points(start_t), points(start_t, p["nodes"]), points(start_t, u["nodes"])
    keep = {"all": ang < 99, "without_57_60": ang < 56}
    out = {"loss_upstream": u["losses"], "loss_port": p["losses"], "upstream_seconds": u["s"],
           "upstream_points_vs_port_projection_max_A": (u["points"] - U).abs().max().item()}
    for name, d in (("port vs upstream", P - U), ("upstream move", U - P0), ("port move", P - P0)):
        out[name] = {k: residual(d, m)[0] for k, m in keep.items()}
        out[name]["raw_rms"] = d.pow(2).sum(-1).mean().sqrt().item()
    a, b = (U - P0).flatten(), (P - P0).flatten()
    out["move_correlation"] = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    out["node_correlation"] = torch.corrcoef(torch.stack([u["nodes"].flatten(), p["nodes"].flatten()]))[0, 1].item()
    out["node_rms"] = {"upstream": u["nodes"].pow(2).mean().sqrt().item(), "port": p["nodes"].pow(2).mean().sqrt().item(),
                       "difference": (u["nodes"] - p["nodes"]).pow(2).mean().sqrt().item()}
    r = {n: residual(d, keep["all"])[1] for n, d in (("diff", P - U), ("upstream", U - P0), ("port", P - P0))}
    out["per_tilt"] = {f"{ang[i]:.0f}": {n: v[i].item() for n, v in r.items()} for i in ang.argsort().tolist()}
    json.dump(out, open(FIG / "upstream_step5.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
