"""How much of the sigma=0 / sigma=20 endpoint spread comes from the +57/+60 tilts?

Same field metric as validate_grid.py, with the 3D gauge fitted on the kept tilts only.
"""
import sys
sys.argv = ["x", "none"]
from validate_grid import *
ang = ref.tilt_angles
b, r = (torch.load(state_path(s), weights_only=False) for s in (0.0, 20.0))
def err(a, c, keep):
    with torch.no_grad():
        d = (a.project_points(POINTS) - c.project_points(POINTS)).double()[:, keep]
    A = c.projection_matrices[keep, 1:3, :3].double().expand(len(d), -1, -1, -1).reshape(-1, 3)
    res = d.reshape(-1, 1) - A @ torch.linalg.lstsq(A, d.reshape(-1, 1)).solution
    return res.reshape(d.shape).pow(2).sum(-1).mean().sqrt().item()
for k in (0, 1, 2, 4, 8):
    for name, keep in (("all", ang.abs() < 99), ("without +57,+60", ang < 56)):
        print(f"step {k} {name:16s} s20-s0 {err(rebuild(r[k]), rebuild(b[k]), keep):6.2f}  s0-start {err(rebuild(b[k]), ref, keep):6.2f}  s20-unperturbed {err(rebuild(r[k]), ref, keep):6.2f}")
for k in (0, 1, 2, 8):
    print(k, "s20 minus unperturbed translation (y,x) at +57, +60:", [(r[k]["translations"] - ref.sample_translations)[i].tolist() for i in ang.argsort()[-2:]])
