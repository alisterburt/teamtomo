# Brief: fused Mojo kernels for the MissAlignment scoring network

Goal (Alister): a fused forward and backward implementation of the MissAlignment
patch-scoring network, in Mojo, for MPS first, to make tilt-series alignment with
`torch-tsa-minimize-learned-misalignment` much faster.

## Where the time goes (00254, 41 tilts, 10 Å/px, M4 Pro MPS, free GPU, median of 5)

- One loss evaluation at 10 Å: 128 patches of 96³, 4.8 s; a full 8-step run is
  about 16 min, mostly about 150 such evaluations.
- Per patch: reconstruction 7 ms, network forward 7 ms, network backward 22 ms.
  The network is 29 of 36 ms.
- Per block, forward plus backward (ms per patch, current MPS path): 9.8, 13.7,
  4.1, 1.5, 0.6, 0.4. Blocks 1 and 2 (96³ and 48³ activations) are 80%.
- A hand-written GroupNorm and plain conv3d were both slower than the current path
  (results/bench_blocks_n4.json).
- Fusing would give an estimated 3× per run if the network fell to about 4 ms per
  patch, or about 6× with the sample mask. Reconstruction is FFT-bound; an earlier
  Mojo attempt on it was not worth it, so it is a later phase.

## The network (torch_estimate_tomogram_misalignment/model.py)

- Six blocks of `Conv3d(3x3x3, padding 1) -> GroupNorm(8 groups, eps 1e-5) -> SiLU`.
  Filters 8, 16, 32, 64, 64, 64; strides 1, 2, 2, 2, 2, 2.
- Then a global average pool, `Linear(64, 16) -> LayerNorm -> SiLU`, a bias-free
  linear score head and a linear log-precision head.
- Input: (N, 1, 96, 96, 96) patches, each normalised to mean 0 and std 1.
- On MPS each conv runs as one conv2d with the depth folded into channels
  (`conv3d_as_conv2d`), because torch's conv3d is slow there.
- Weights are frozen: the backward pass needs only the gradient with respect to
  the input patch, never weight gradients. The loss backpropagates `score * p`
  with p = exp(log_precision) detached, so only d score / d input is needed.
- Rough count: forward about 1.75 GFLOP per patch, input-gradient backward about
  the same. Block 1 writes 28 MB of activations per patch, so unfused it is
  memory-bound. Fusing conv + GroupNorm + SiLU, plus recomputation in the
  backward, is where the win is.

## Accuracy

- Check every kernel against torch, forward and input gradient, on random and
  real patches (CPU float32 reference).
- Run-to-run spread from float rounding alone reaches about 5 Å by the end of the
  schedule, so end-to-end alignment distance is no test. Judge kernels by
  per-patch agreement, and the whole thing by final loss and by ribosome FSC
  (alignment-vs-ribosomes tab).
- Half precision on MPS is being measured in the missa-parity tab; its answer
  says how much precision the gradients can lose.

## Code and data

- Branch missa-speed on origin (latest 10c92772). Scripts are in
  packages/wip/missa-speed: profile_eval.py, profile_layers.py, bench_blocks.py,
  run.py, compare.py. Data: ~/Programming/missa-spike/data (00254). Run with the
  worktree's .venv python directly (wip packages are not in the uv workspace).
- Mojo context: the memory notes on Mojo backends (teamtomo-mojo-utils, the
  zero-copy torch interop) and the mojo skills.

## Rules

- Every GPU job goes through ~/.claude/scripts/gpuq with honest -g/-m.
- Report with a concise artifact.
- No Warp references in package code.
