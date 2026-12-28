"""Per-layer forward and backward time of the scoring network on MPS.

For each block (conv, GroupNorm, SiLU) times the forward of each op and the
backward of the whole block, median of repeats, on realistic 96^3 input.
usage: python profile_layers.py [n_patches]
"""

import json
import sys

import torch
import torch.nn.functional as F
from common import DEVICE, OUT, timed
from torch_estimate_tomogram_misalignment import load_pretrained_model
from torch_estimate_tomogram_misalignment.model import conv3d_as_conv2d

n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
model = load_pretrained_model(3).to(DEVICE).eval().requires_grad_(False)
x = torch.randn(n, 1, 96, 96, 96, device=DEVICE)
rows = []
for i, block in enumerate(model.blocks):
    conv = block.conv

    def c(x=x, conv=conv):
        return conv3d_as_conv2d(x, conv.weight, conv.bias, conv.stride[0])

    def c3(x=x, conv=conv):
        return conv(x)

    with torch.no_grad():
        y = c()
        z = block.norm(y)
    t_conv = timed(lambda: c(), repeats=5)[0]
    t_conv3d = timed(lambda: c3(), repeats=5)[0]
    t_norm = timed(lambda: block.norm(y), repeats=5)[0]
    t_silu = timed(lambda: F.silu(z), repeats=5)[0]
    xg = x.detach().requires_grad_()

    def fwd_bwd(xg=xg, block=block):
        xg.grad = None
        block(xg).sum().backward()

    t_fb = timed(fwd_bwd, repeats=5)[0]
    row = {
        "block": i + 1, "in": list(x.shape[1:]), "out": list(y.shape[1:]),
        "ms_per_patch": {
            "conv (as conv2d)": 1e3 * t_conv / n, "conv3d": 1e3 * t_conv3d / n,
            "groupnorm": 1e3 * t_norm / n, "silu": 1e3 * t_silu / n,
            "block forward+backward": 1e3 * t_fb / n,
        },
    }
    rows.append(row)
    print(json.dumps(row), flush=True)
    with torch.no_grad():
        x = block(x)
(OUT / f"profile_layers_n{n}.json").write_text(json.dumps(rows, indent=1))
