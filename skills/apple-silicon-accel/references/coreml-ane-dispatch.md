# Core ML Apple Neural Engine (ANE) Dispatch & Co-Execution

## 1. ANE Hardware Constraints

The 16-core Apple Neural Engine is a fixed-function FP16/INT8 convolution and matrix engine separate from the Metal GPU:

- Prefers 4D tensors in `[B, C, 1, S]` or `[B, C, H, W]` layout where `C` is aligned to multiples of `32` (or `64`) and `S` (`H * W`) is aligned to multiples of `16` or `32`.
- Executes `nn.Conv2d(..., kernel_size=1)` and `3x3` spatial convolutions at `2.5x-3.8x` higher throughput and up to `9x` better energy efficiency than the same chip's GPU on conv-heavy vision/UNet backbones.
- Rejects `float64`, dynamic shapes, in-place slice mutations, and data-dependent control flow (`nonzero`, boolean scatter).
- Standard PyTorch `nn.GroupNorm(G, C)` lowers to **5D** `[B, G, C//G, H, W]` reshapes in Core ML MIL, causing subgraph splits; rewrite `GroupNorm` in strictly **4D** `[B, G, C//G, H*W]` with `torch.rsqrt` and pre-fold scalar time/FiLM projections into `norm2` affine tensors before export.

## 2. Rewriting PyTorch Subgraphs for ANE Residency

1. Replace `nn.Linear(in_dim, out_dim)` on spatial tokens with `nn.Conv2d(in_dim, out_dim, kernel_size=1)` or pre-fold step-invariant FiLM projections on the host.
2. Export via `torch.jit.trace` (PyTorch <=2.7) or `torch.export.export(...).run_decompositions({})` (PyTorch >=2.8) with `minimum_deployment_target=ct.target.macOS14`, `compute_precision=ct.precision.FLOAT16`, and `compute_units=ct.ComputeUnit.CPU_AND_NE` (targeting ANE explicitly so Metal GPU remains free).
3. Verify `0` `linear` ops and `0` 5D reshapes in the MIL op histogram via `profile_ane_placement`.

## 3. Heterogeneous GPU + ANE Co-Execution & Straggler ETA Gating

When parallelizing independent trajectories or batches across **ANE (`CPU_AND_NE`) + Metal GPU (`MLX`)** over Unified Memory:

- **Straggler Tail Trap**: When ANE runs `2.5x-3x` faster per packet than the Metal GPU (for example `2.70 s` vs `7.15 s` per `B=2` `512x512` ODE packet on base M4), naive lock-free work-stealing lets the slower GPU grab a late packet (`ANE=10, GPU=6`) and stall total wall time (`26.8 s` vs `21.6 s` ANE-only) while ANE sits idle for the final `10+` seconds.
- **Fix (Real-Time ETA Straggler Guard)**: Track each engine's exponential moving average packet time `t_self`, `t_peer` and in-flight remaining time `peer_rem`. Forbid the slower worker from popping a new packet whenever `t_self >= peer_rem + remaining_packets * t_peer`, yielding tail packets to the faster engine so `Hetero (ANE + GPU)` strictly beats `min(T_ANE, T_GPU)`.
