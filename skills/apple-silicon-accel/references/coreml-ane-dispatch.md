# Core ML Apple Neural Engine (ANE) Dispatch & Co-Execution

## 1. ANE Hardware Constraints

The 16-core Apple Neural Engine is a fixed-function FP16/INT8 convolution and matrix engine separate from the Metal GPU:

- Prefers 4D tensors in `[B, C, 1, S]` or `[B, C, H, W]` layout where `C` is aligned to multiples of `32` (or `64`) and `S` (`H * W`) is aligned to multiples of `16` or `32`.
- Executes `nn.Conv2d(..., kernel_size=1)` and `3x3` spatial convolutions at `2.5x-3.8x` higher throughput and up to `9x` better energy efficiency than the same chip's GPU on conv-heavy vision/UNet backbones.
- Rejects `float64`, dynamic shapes, in-place slice mutations, and data-dependent control flow (`nonzero`, boolean scatter).
- Standard PyTorch `nn.GroupNorm(G, C)` lowers to **5D** `[B, G, C//G, H, W]` reshapes in Core ML MIL, causing subgraph splits; rewrite `GroupNorm` in strictly **4D** `[B, G, C//G, H*W]` with `torch.rsqrt` and pre-fold scalar time/FiLM projections into `norm2` affine tensors before export.

## 2. Rewriting PyTorch Subgraphs for ANE Residency

1. Replace `nn.Linear(in_dim, out_dim)` on spatial tokens with `nn.Conv2d(in_dim, out_dim, kernel_size=1)` or pre-fold step-invariant FiLM projections on the host.
2. Export via `torch.export.export(...).run_decompositions({})` (primary across PyTorch `2.7`–`2.16+`; PyTorch `2.16` removed the legacy `torch.jit.trace` / `torch.jit.script` frontends — use `torch.export` for ahead-of-time Core ML export and `torch.compile` for JIT execution) with `minimum_deployment_target=ct.target.macOS14`, `compute_precision=ct.precision.FLOAT16`, and `compute_units=ct.ComputeUnit.CPU_AND_NE` (targeting ANE explicitly so Metal GPU remains free).
3. Verify `0` `linear` ops and `0` 5D reshapes in the MIL op histogram via `profile_ane_placement`.

## 3. Heterogeneous GPU + ANE Co-Execution & Straggler ETA Gating

When parallelizing independent trajectories or batches across **ANE (`CPU_AND_NE`) + Metal GPU (`MLX`)** over Unified Memory:

- **Straggler Tail Trap**: When ANE runs `2.5x-3x` faster per packet than the Metal GPU (for example `2.59 s` vs `6.92 s` per `B=2` `512x512` Heun packet on base M4), naive lock-free work-stealing lets the slower GPU grab a late packet (`ANE=10, GPU=6`) and stall total wall time (`26.36 s` vs `20.74 s` ANE-only) while ANE sits idle for the final seconds.
- **Fix (Real-Time ETA Straggler Guard)**: Track each engine's exponential moving average packet time `t_self`, `t_peer` and in-flight remaining time `peer_rem`. Forbid the slower worker from popping a new packet whenever `t_self >= peer_rem + remaining_packets * t_peer`, yielding tail packets to the faster engine (for example shifting `AB2` from `ANE=10, GPU=6` at `13.78 s` to `ANE=12, GPU=4` at `11.55 s`, `+19%` faster).

## 4. Unified-Memory SLC & DRAM Bandwidth Contention Law

Co-executing Metal GPU + 16-Core ANE is **not** universally faster than dedicated 16-Core ANE (`CPU_AND_NE`) alone:

- **Empirical Proof on Base M4 (`Mac16,12`, `120 GB/s` LPDDR5X, `12 MiB` SLC)**: On a `512x512` U-Net (`~25 MiB` active feature maps > `12 MiB` SLC), running `16` `AB2` draws (`8` packets of `B=2`) on dedicated 16-Core ANE finishes in **`10.94 s`** (`1,367 ms/packet`, `2.51 TFLOP/s`). Running `ANE=12 + MLX GPU=4` concurrently takes **`11.55 s`**, meaning `6` ANE packets take `11,553 ms` (**`1,925 ms/packet` — a `+41%` per-packet slowdown**).
- **Physical Cause**: Once active working sets spill past `0.5 * SLC`, waking a bandwidth-bound Metal GPU worker (`0.93-0.98 TFLOP/s`) thrashes the shared `12 MiB` SLC and steals `~30%-40%` of the shared `120 GB/s` unified DRAM bus from the `2.5x` faster (and `~9x` more energy-efficient) 16-Core ANE.
- **Routing Rule**:
  - **Base chips (`120-153 GB/s`, `M1-M4` Base) with working set `> 0.5 * SLC`**: Route `100%` of static conv/attention inference to **Pure-4D Core ML 16-Core ANE (`CPU_AND_NE`)** and leave the Metal GPU idle (or reserved strictly for tiny boundary/FFT post-steps).
  - **SLC-resident shapes (`working_set <= 0.5 * SLC`) or Pro/Max/Ultra bandwidth tiers (`>= 273 GB/s`)**: Enable **ETA-Gated `ANE + MLX GPU` co-execution** so both compute engines saturate without starving DRAM bandwidth.
