# torch-subtract-microtubules-tilt-series

*Work in progress.* Model microtubules in 3D and subtract their projections
from cryo-ET tilt images, so that what is bound to or inside the microtubules
can be aligned and averaged without the tubulin lattice dominating.

The idea of doing this in tilt series comes from Mart So-Last's
[mt-subtract](https://github.com/mgflast/mt-subtract); see [Credits](#credits).

```python
from torch_segment_tomogram import predict_probabilities
from torch_subtract_microtubules_tilt_series import (
    model_microtubules,
    subtract_microtubules,
    trace_microtubules,
)

# images: (t, h, w) preprocessed tilt images, tilt_series: TiltSeries
# tomogram: (d, h, w) reconstructed from them, all at 10 Å/px
probabilities = predict_probabilities(tomogram, 10.0, feature="microtubule")
traces = trace_microtubules(probabilities, pixel_spacing=10.0)
model = model_microtubules(tilt_series, images, tomogram, traces, pixel_spacing=10.0)
subtracted, microtubules, transfer = subtract_microtubules(
    tilt_series, images, model, pixel_spacing=10.0
)
```

Any segmentation works, and so do axes traced by another program: `traces` is a
list of `(n, 3)` zyx voxel coordinates, one point per voxel of arc length.
[torch-segment-tomogram](../../algorithms/torch-segment-tomogram) is not a
dependency; it downloads the easymode network from Hugging Face at a pinned
revision and checks its sha256. This package has no weights of its own.

## Method

1. **Trace** (`trace_microtubules`). Smoothed with a Gaussian, the
   probabilities of a 250 Å wide cylinder have a ridge along its axis. Each
   axis is followed from its best seed: step along the tangent, then mean shift
   back onto the ridge in the normal plane. A smoothing spline goes through the
   points.
2. **Geometry** (`microtubule_geometry`). Every voxel within `radius` of an axis
   gets cylindrical coordinates (r, phi, s), in a frame carried along the axis
   without twist. A voxel near two microtubules belongs to both.
3. **Model** (`MicrotubuleModel`). density = amplitude(s) * (profile(r) +
   lattice(r, phi, s)), around a smoothly displaced axis. The lattice is the
   first three helical harmonics of a 13-protofilament, 3-start microtubule:
   the protofilaments and the two strongest terms of the 41 Å monomer layer
   line. Each has a complex radial profile per microtubule, and the lattice may
   drift slowly along and around the axis.
4. **Lattice search** (`estimate_lattice`). The monomer repeat, the twist of the
   protofilaments and the hand are the ones with the most power in those
   harmonics in the tomogram. The repeat is measured, not assumed, so an error
   of a few percent in the pixel size does no harm.
5. **Fit and subtract in tilt space**, as in
   [torch-subtract-membranes-tilt-series](../torch-subtract-membranes-tilt-series),
   from which the projection, the per-tilt transfer fit and the low-pass are
   imported. The transfer absorbs CTF, dose filtering and scale.

Because the model is 3D, a microtubule that is inclined to the image plane
needs no special care: the projection shortens its repeat in each tilt. All
tilts share one model, so it has few parameters to fit noise with.

## Results

One tilt series of a *Chlamydomonas* lamella (CZI cryoET data portal, dataset
10302, run 29082023_NNPKrios_Arctis_Autotem_Position_110; 32 tilts) at 10 Å/px,
with seven microtubules inclined 10-31° to the tomogram plane. mt-subtract ran
on the full-size images with the same axes, projected with the same alignment.

| | this package | radial profile only | mt-subtract |
|---|---|---|---|
| 30 Å low-passed tomogram variance left in the wall | 0.785 | 0.896 | 0.828 |
| the same, axes moved to where there is no microtubule | 0.998 | | 0.989 |
| wall contrast left (mean over angle and length) | 0.4% | 4.9% | 5.2% |
| 1/41 Å layer-line power left in the wall, incl. noise | 0.67 | 1.00 | 0.86 |
| signal kept of synthetic particles in the lumen | 0.97 | | 0.95 |
| the same, outside the wall | 0.99 | | 0.98 |

The seven traces are the seven microtubules of the portal's annotation: 99.8% of
its 5715 template-matched tubulins lie within 160 Å of an axis, at 110 ± 7 Å.
The fit took 33 s on an M4 Pro GPU (2.2 million voxels, 4.8 GB).

## Limitations

- Microtubule singlets with 13 protofilaments and a 3-start helix; pass
  `n_protofilaments` for another number (one for the whole tilt series), or
  `None` for the radial profile only. Doublets and triplets are not modelled.
- The lattice is modelled at monomer level (41 Å); alpha and beta tubulin are
  not told apart, so a decoration with an 80 Å repeat is not removed.
- Anything that repeats with the lattice along a whole microtubule is part of
  the average and is removed with it.
- Global alignment only: the local shifts of a `TiltSeries` are ignored.
- Only traced microtubules are subtracted, and only along their traced length.

## Credits

- Mart So-Last: [mt-subtract](https://github.com/mgflast/mt-subtract), which
  traces microtubules in the tomogram and subtracts their lattice from the tilt
  images, and [easymode](https://github.com/mgflast/easymode), whose network
  segments them.
- The subtraction in mt-subtract is Pengxin Chai's
  [multi-curve-fitting](https://github.com/PengxinChai/multi-curve-fitting) and
  [tubulin-lattice-subtraction](https://github.com/PengxinChai/tubulin-lattice-subtraction),
  which average the 41 Å repeat along each filament in each image.

This package shares the aim and the workflow, but no code: it models the
lattice in 3D instead of averaging it per image. **If you use it, please cite:**

- So-Last, M. G. F. *mt-subtract.* <https://github.com/mgflast/mt-subtract>
- Chai, Rao & Zhang (2022). *Multi-curve fitting and tubulin-lattice signal
  removal for structure determination of large microtubule-based motors.*
  J. Struct. Biol. [10.1016/j.jsb.2022.107897](https://doi.org/10.1016/j.jsb.2022.107897)
- If you segment with easymode: So-Last, Burt, Hale & Allegretti (2026).
  *Easymode: general pretrained networks for cellular cryo-ET enable flexible
  approaches to subtomogram averaging.* bioRxiv.
  [10.64898/2026.05.19.726344](https://doi.org/10.64898/2026.05.19.726344)
