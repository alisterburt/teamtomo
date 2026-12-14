# MissAlignment parity spike: warpylib vs teamtomo subvolumes

Question: can `torch_reconstruct_tomogram._reconstruct_subvolume` on a
`torch_tilt_series.TiltSeries` stand in for warpylib's
`TiltSeries.reconstruct_subvolumes_single` as the input to the pretrained
easymode MissAlignment networks?

**Answer: yes, after two changes to the teamtomo reconstruction.** Change the
weight normalisation to divide by `max(w, 1)` and drop the sinc² division.
With those changes the subvolumes match warpylib to float precision and the
scores match to ≤0.015 on every iteration model. Gradients agree too.

## Data

warpylib's test tilt series `testdata/00254`: EMPIAR-10499, 41 tilts, 10 Å/px,
Warp global alignment, all grids trivial. 10 Å is the downsample-1 pixel size
the networks expect. The stack is centre-cropped from 630x652 to 624x648 so
that downsample 1/2/3 all give even sizes (warpylib's rounding factors are
then 1). The volume is taken as 6480x6240x1500 Å. MissAlignment's position grid
gives 9 / 16 / 128 patches at 30 / 20 / 10 Å.

## Environment (not the workspace venv)

warpylib needs `torch-projectors`. Its macOS wheel (0.13.1) only works with
torch 2.6.0: with 2.8 it imports but its CPU kernel is registered under the
wrong dispatch key, and with 2.7, 2.9 and 2.10 it does not load.

    uv venv --python 3.12 env
    uv pip install torch==2.6.0 torch-projectors==0.13.1 warpylib==1.2.0 matplotlib einops \
        -e packages/algorithms/torch-reconstruct-tomogram \
        -e packages/algorithms/torch-estimate-tomogram-misalignment
    MISSA_DATA=/dir/with/00254.xml+00254.stack.mrc env/bin/python parity.py   # also sweep.py, grad.py, variants.py

## Conventions

| | warpylib / MissAlignment | teamtomo default | needed for parity |
|---|---|---|---|
| pixel size | stack 10 Å × downsample (3/2/1 → 30/20/10 Å), Fourier crop to even size `(n//d+1)//2*2` | `pixel_spacing`; `output_pixel_spacing` Fourier-rescales per patch | same downsampled images |
| tilt preprocessing | plane subtraction; reflect-pad 128 px + soft rectangular mask; hard bandpass with high-pass at 1/96 cyc/px and no low-pass; normalise the whole image; no inversion | `preprocess_tilt_series_images`: same steps, but normalises on the central crop | either works (`low=1/96`); tt preprocessing gives score r=0.9998 |
| coordinates | (x, y, z) Å from the volume corner | (z, y, x) Å from the volume centre; Warp z flip in `from_warp_xml` | `flip(xyz - vol/2)`; no axis or handedness flip found |
| extraction | `subpixel_crop_2d` at `size*oversampling` = 192, zero padding, no mask | the same function, 2×96 = 192 | identical |
| insertion | torch-projectors, linear, rfft, cut off at the Nyquist sphere | torch-fourier-slice, linear, `fftfreq_max=0.5` | identical (a corner fill of 1.0 makes it worse) |
| **weight normalisation** | `data * clamp(w,0,1) / clamp(w,1e-6)`, i.e. divide by `max(w,1)` | divide by `w` where `w > 1e-3` | **use `max(w,1)`** |
| **gridding correction** | none (`correct_attenuation=False`) | divide by sinc² | **none** |
| crop | ifftshift, central 96 of 192 | fftshift, central 96 | identical |
| CTF | `apply_ctf=False` in the pretrained schedule | none | n/a |
| patch normalisation | per patch, mean 0, unbiased std 1 (`clamp 1e-6`) | (scorer side) | done in the scorer wrapper |
| aggregation | `sum(s·p)/sum(p)`, `p = exp(logprec).detach()`, no clipping | | |

## Results

`figures/parity.png`, `figures/parity.json`: voxelwise and score parity

| downsample | variant | patch corr | iterN mean score, warpylib → tt | per-patch score r |
|---|---|---|---|---|
| 3 (iter1) | tt default | 0.914 | -3.70 → 8.37 | 0.75 |
| 3 | tt matched | 1.0000 | -3.70 → -3.70 | 1.0000 (max diff 0.006) |
| 2 (iter2) | tt default | 0.914 | 6.49 → 19.98 | 0.55 |
| 2 | tt matched | 1.0000 | 6.49 → 6.49 | 1.0000 (0.003) |
| 1 (iter3-8) | tt default | 0.914 | iter5 3.90 → -2.38 | 0.81-0.90 |
| 1 | tt matched | 1.0000 | equal to 0.001 | 1.0000 (≤0.015) |
| 1 | tt matched + tt preproc | 0.9999 | iter8 7.39 → 7.45 | 0.9998 |

Default teamtomo boosts sparsely sampled Fourier voxels (w < 1), so the
spectrum comes out whiter and the networks are out of distribution.

`figures/sweep_shifts.png`, `figures/sweep_grid3x3.png`: mean score against
known misalignment (random per-tilt shifts; random 3x3 `GridMovement` warp;
σ = 0-160 Å, 2 seeds). The warpylib and tt-matched curves lie on top of each
other for iter1-8. tt default is still monotonic, but compressed and offset,
and slightly non-monotonic above 10 Å at downsample 1. Scores saturate at
σ ≈ 20 Å at 10 Å/px and σ ≈ 40 Å at 30 Å/px.

`figures/grad.json`: gradients with respect to the per-tilt shifts flow through
the teamtomo path. Autograd and finite difference agree (0.05175 vs 0.05178)
and cos(grad_tt, grad_warp) = 0.99999. One LBFGS step (strong Wolfe, as in
`optimize_global`) from a 2 px perturbation follows the same trajectory for
both reconstructors: 14.0 → 8.25 at downsample 3 (iter1). The RMS shift error
against the known perturbation did not go down (84 → 90 Å; rotation and the
z-shift gauge were not removed). At downsample 1 with a 28 Å start the score is
already saturated and LBFGS barely moves (8.528 → 8.525). That is behaviour of
the method, not of the reconstructor, and should be studied in the port.

Also: `optimize_global` returns `sum(sp)/sum(p)` from the closure but
backpropagates `sum(sp)·(b/N)`. The gradient is therefore off by a factor of
about `sum(p)` relative to the returned loss, which changes the strong-Wolfe
Armijo test. A faithful port has to keep this quirk; a cleaner port would fix
it and retest.
