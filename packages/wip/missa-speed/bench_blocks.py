"""Per block, forward+backward ms per patch on MPS for each implementation choice.

conv: nn.Conv3d vs conv3d_as_conv2d. norm: F.group_norm vs a hand-written
GroupNorm (mean and variance over reshaped groups). Median of 7 repeats; also
checks the hand-written norm against F.group_norm.
usage: python bench_blocks.py [n_patches]
"""

import json
import sys

import torch
import torch.nn.functional as F
from common import DEVICE, OUT, timed
from torch_estimate_tomogram_misalignment import load_pretrained_model
from torch_estimate_tomogram_misalignment.model import conv3d_as_conv2d


def group_norm(x, groups, weight, bias, eps=1e-5):
    n, c = x.shape[:2]
    g = x.reshape(n, groups, -1)
    mean = g.mean(-1, keepdim=True)
    var = (g - mean).square().mean(-1, keepdim=True)
    y = ((g - mean) * torch.rsqrt(var + eps)).reshape(x.shape)
    shape = (1, c) + (1,) * (x.ndim - 2)
    return y * weight.reshape(shape) + bias.reshape(shape)


n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
model = load_pretrained_model(3).to(DEVICE).eval().requires_grad_(False)
x = torch.randn(n, 1, 96, 96, 96, device=DEVICE)
rows = []
for i, block in enumerate(model.blocks):
    conv, norm = block.conv, block.norm
    convs = {
        "conv3d": lambda x, conv=conv: conv(x),
        "conv2d": lambda x, conv=conv: conv3d_as_conv2d(x, conv.weight, conv.bias, conv.stride[0]),
    }
    norms = {
        "F.group_norm": lambda y, norm=norm: norm(y),
        "manual": lambda y, norm=norm: group_norm(y, norm.num_groups, norm.weight, norm.bias, norm.eps),
    }
    with torch.no_grad():
        y = convs["conv3d"](x)
        err = (norms["manual"](y) - norms["F.group_norm"](y)).abs().max().item()
    row = {"block": i + 1, "in": list(x.shape[1:]), "manual_norm_max_error": err}
    for cn, cf in convs.items():
        for nn_, nf in norms.items():
            xg = x.detach().requires_grad_()

            def fb(xg=xg, cf=cf, nf=nf):
                xg.grad = None
                F.silu(nf(cf(xg))).sum().backward()

            row[f"{cn} + {nn_}"] = 1e3 * timed(fb, repeats=7)[0] / n
    rows.append(row)
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) and k != "manual_norm_max_error" else v) for k, v in row.items()}), flush=True)
    with torch.no_grad():
        x = block(x)
(OUT / f"bench_blocks_n{n}.json").write_text(json.dumps(rows, indent=1))
