"""Upstream vs port after schedule step 2, each continuing from its own step 1 (sigma=0)."""
import json
from upstream_anchoring import *
ref = tt_tilt_series(10.0)
u = torch.load(path("upstream"), weights_only=False)
p = torch.load(FIG / "validate_C_sigma0.pt", weights_only=False)
ang, start = ref.tilt_angles, ref.sample_translations.clone()
U = {0: start, 1: u[1]["final"], 2: u[2]["final"]}
P = {k: p[k]["translations"] for k in (0, 1, 2)}
proj = ref.projection_matrices[:, 1:3, :3].double()
def err(a, b, keep):
    """3D gauge fitted on the kept tilts only -> rms, per-tilt residual (kept)."""
    d, A = (a - b).double()[keep].reshape(-1, 1), proj[keep].reshape(-1, 3)
    r = (d - A @ torch.linalg.lstsq(A, d).solution).reshape(-1, 2).norm(dim=-1)
    return r.pow(2).mean().sqrt().item(), r
allt, wo = ang < 99, ang < 56
out = {"loss_upstream": [u[2]["losses"][0], u[2]["losses"][-1]], "loss_port": [p[2]["losses"][0], p[2]["losses"][-1]]}
print(out, "evals in kept rounds", len(u[2]["losses"]), len(p[2]["losses"]), "upstream evals all rounds", sum(len(r["losses"]) for r in u[2]["rounds"]))
for name, a, b in (("port vs upstream, step 1", P[1], U[1]), ("port vs upstream, step 2", P[2], U[2]),
                   ("upstream step 2 vs start", U[2], start), ("port step 2 vs start", P[2], start),
                   ("upstream step 2 vs step 1", U[2], U[1]), ("port step 2 vs step 1", P[2], P[1])):
    out[name] = {"all": err(a, b, allt)[0], "without_57_60": err(a, b, wo)[0]}
    print(f"{name:28s} all {out[name]['all']:6.2f}  without +57,+60 {out[name]['without_57_60']:6.2f}")
r = err(P[2], U[2], allt)[1]
print("per-tilt port-upstream:", [(round(ang[i].item()), round(r[i].item(), 1)) for i in ang.argsort().tolist()])
for i in ang.argsort()[-2:].tolist():
    print(f"{ang[i]:.0f}: move from start (y,x) upstream {[round(v,1) for v in (U[2]-start)[i].tolist()]} port {[round(v,1) for v in (P[2]-start)[i].tolist()]}")
out["per_tilt_port_vs_upstream_step2"] = {f"{ang[i]:.0f}": r[i].item() for i in ang.argsort().tolist()}
json.dump(out, open(FIG / "upstream_step2.json", "w"), indent=1)
