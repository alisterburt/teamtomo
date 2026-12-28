"""Sample mask for 00254 from easymode's void network, and the patches it keeps.

Reconstructs the patch grid's volume (SAMPLE_THICKNESS by the cropped field
of view, centred) at the start alignment at 20 Å, with each tilt weighted by
cos(tilt) and the insertion weights floored at 2: without these easymode's
networks mark this dataset as all void. Segments the void (outside the sample
or poor data) and saves sample = not void to results/sample_mask.pt, a
central-slice figure, and the share of 10 Å patches each min_sample_fraction
keeps.
usage: python sample_mask.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from common import DEVICE, IMAGE_SHAPE, OUT, POINTS, SAMPLE_THICKNESS, raw_stack, start_alignment
import torch_reconstruct_tomogram.reconstruct as recon
from torch_reconstruct_tomogram import reconstruct_subvolume
from torch_tilt_series import preprocess_tilt_series_images
from torch_segment_tomogram import predict_probabilities
from torch_tsa_minimize_learned_misalignment import patch_sample_fractions

SPACING = 20.0
_insert = recon.insert_central_slices_rfft_3d_multichannel


def insert_floored(*args, **kwargs):
    volume, weights = _insert(*args, **kwargs)
    return volume, weights.clamp(min=2.0)


recon.insert_central_slices_rfft_3d_multichannel = insert_floored
side = int(max(IMAGE_SHAPE) / SPACING)
ts = start_alignment()
ts.to(DEVICE)
with torch.no_grad():
    cube = reconstruct_subvolume(
        ts,
        torch.zeros(3, device=DEVICE),
        side,
        output_pixel_spacing=SPACING,
        images=preprocess_tilt_series_images(raw_stack().to(DEVICE))
        * torch.cos(torch.deg2rad(torch.as_tensor(ts.tilt_angles, device=DEVICE))).float()[
            :, None, None
        ],
        preprocess=False,
    ).cpu()
d = int(SAMPLE_THICKNESS / SPACING)
h, w = (int(s / SPACING) for s in IMAGE_SHAPE)
# segment a slab twice the patch grid's thickness for context, with slices
# 10 Å apart (the network does not resample z), then keep the patch grid's part
context = 2 * d
z0, y0, x0 = (side - context) // 2, (side - h) // 2, (side - w) // 2
slab = cube[z0 : z0 + context, y0 : y0 + h, x0 : x0 + w].contiguous()
slices = torch.nn.functional.interpolate(
    slab[None, None], size=(2 * context, h, w), mode="trilinear", align_corners=False
)[0, 0]
void = predict_probabilities(slices, SPACING, "void", device=DEVICE).cpu()
void = torch.nn.functional.interpolate(
    void[None, None], size=(context, h, w), mode="trilinear", align_corners=False
)[0, 0]
lo = (context - d) // 2
tomo = slab[lo : lo + d]
sample = (1 - void[lo : lo + d]).clamp(0, 1).contiguous()
volume = (SAMPLE_THICKNESS, *IMAGE_SHAPE)
torch.save({"sample": sample, "volume_shape": volume, "pixel_spacing": SPACING}, OUT / "sample_mask.pt")

fractions = patch_sample_fractions(sample, volume, POINTS, 96 * 10.0)
kept = {str(t): int((fractions >= t).sum()) for t in (0.1, 0.25, 0.5)}
summary = {"patches": len(POINTS), "kept": kept, "sample_share": float(sample.mean())}
print(json.dumps(summary), flush=True)
(OUT / "sample_mask.json").write_text(json.dumps(summary, indent=1))

fig, ax = plt.subplots(1, 3, figsize=(12, 4))
ax[0].imshow(tomo[d // 2], cmap="gray")
ax[0].set_title("central slice, 20 Å")
ax[1].imshow(sample[d // 2], vmin=0, vmax=1)
ax[1].set_title("sample (1 - void)")
ax[2].imshow(sample[:, h // 2], vmin=0, vmax=1, aspect="auto")
ax[2].set_title("xz section")
for a in ax:
    a.set_axis_off()
fig.tight_layout()
fig.savefig(OUT / "sample_mask.png", dpi=110)
