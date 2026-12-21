---
name: apple-silicon-accel
description: Diagnose, accelerate, port, and numerically verify machine learning, scientific computing, vision, and diffusion workloads on Apple Silicon Macs (M1, M2, M3, M4, M5) across PyTorch MPS, MLX (mx.compile and custom Metal shaders), and Core ML Apple Neural Engine (ANE). Use whenever the user asks to speed up PyTorch on Mac, achieve CUDA-class throughput on Apple Silicon, fix MPS accuracy bugs or slowdowns, port PyTorch modules to MLX or Core ML ANE, write fused Metal kernels, tune unified memory or SLC batch sizes, or run Roofline benchmarks and numerical parity gates via the apple-silicon-accel MCP server.
---

# apple-silicon-accel

Bring PyTorch, scientific computing, diffusion, and vision workloads close to the physical compute and unified-memory Roofline of Apple Silicon (MPS, MLX, Custom Metal Kernels, and Core ML ANE) while enforcing strict fail-closed numerical parity against a CPU fp32 reference.

## When to Use

- Accelerating slow PyTorch training or inference on Apple Silicon (M1 through M5 series)
- Debugging numerical divergence or silent tensor corruption between PyTorch CPU and PyTorch MPS
- Porting compute-heavy or bandwidth-bound PyTorch models (UNet, DiT, ConvNeXt, ViT, PDE solvers) to native MLX (`mx.compile`) or Core ML ANE
- Writing custom single-pass fused Metal Shading Language (MSL) kernels via `mx.fast.metal_kernel`
- Bypassing agent sandbox GPU isolation (`IOAccelerator` blocks) by delegating hardware probes, parity checks, and Roofline benchmarks to the user-space `apple-silicon-accel` MCP server

## Steps

### 1. Establish a Fail-Closed Numerical Parity Gate First

Never optimize blind. Before changing tensor layouts, dtypes, or backends, lock a deterministic CPU `float32` reference output on fixed seed and representative inputs.

1. If the `apple-silicon-accel` MCP server is connected, call `probe_silicon_roofline` to inspect chip generation, GPU/ANE core counts, unified memory bandwidth, estimated System Level Cache (SLC), and thermal state (`NSProcessInfo.thermalState`).
2. Define a parity check (`verify_numerical_parity`) comparing candidate outputs against CPU `float32` on RMSE, max absolute error, and domain invariants (such as boundary conditions, conservation laws, or zero anchor error).
3. Reject any optimization whose parity error exceeds tolerance (`RMSE < 1e-3` for `fp32` paths, or calibrated mixed-precision tolerance for `fp16` / `bf16`).

### 2. Eliminate PyTorch MPS Traps (Static AST + One-Line `guard_mps_runtime` Hook)

Run `audit_pytorch_mps_traps` (optionally passing `runtime_entrypoint` and `runtime_input_shapes` for multi-file repos) or wrap any third-party `nn.Module` in `with guard_mps_runtime(model):` (`references/pytorch-mps-traps.md`) to catch and fix these four bottlenecks first:

1. **Non-contiguous sliced weights in `F.conv2d` / `F.linear`**: PyTorch MPS conv dispatch can misread outer channel strides on narrow-sliced parameter views such as `weight[:, 1:]`, causing silent `O(1)` numerical corruption. Always materialize `.contiguous()` on sliced weight views (or use `guard_mps_runtime(model, auto_fix_contiguous=True)` to hot-heal third-party libraries on the fly) and replace manual channel slices with `.chunk(2, dim=1)`.
2. **`GroupNorm` + `channels_last` layout thrashing**: Unlike CUDA cuDNN NHWC kernels, MPS `GroupNorm` frequently expects contiguous NCHW and inserts dozens of hidden layout copies per forward pass when `memory_format=torch.channels_last` is forced. Keep `GroupNorm`-heavy UNets in contiguous `NCHW` on MPS unless micro-benchmarked faster.
3. **`torch.autocast("mps", dtype=torch.bfloat16)` cast ping-pong**: Eager `autocast` inserts per-op `fp32 <-> bf16` casts around normalization and elementwise layers. On small and medium spatial models, run pure `fp32` or explicit `fp16` shadow weights with `fp32` state accumulation instead of eager `autocast`.
4. **Host-device sync stalls and SLC batch sizing**: Remove `.item()`, `.cpu()`, and `bool(tensor)` inside inner sampling or training loops. Size inference micro-batches so active feature maps fit inside the chip's System Level Cache (`B = clamp(floor(0.5 * SLC_bytes / working_set_bytes_per_draw), 1, max_batch)`), preventing spill to main LPDDR DRAM.

### 3. Port Bandwidth-Bound Loops to Native MLX (`mx.compile` + `fast::*`)

When PyTorch MPS hits eager command-buffer dispatch overhead or un-fused normalization barriers, port the hot forward pass to MLX (`references/mlx-compile-and-metal.md`):

1. Convert PyTorch `NCHW` weights (`[O, I, H, W]`) to MLX `NHWC` (`[O, H, W, I]`) once at load time via zero-copy NumPy views in Unified Memory.
2. Use `mlx.nn.GroupNorm(num_groups, dims, eps=1e-5, pytorch_compatible=True)` so MLX dispatches its fused C++ Metal kernel (`fast::group_norm`).
3. Wrap pure stateless step functions (for example, a full Heun or RK2 ODE step) in `mx.compile` so elementwise ops (`SiLU`, `FiLM` scale-shift, residual adds, Euler updates) fuse into minimal Metal dispatches, evaluating `mx.eval(...)` only at outer step or batch boundaries.
4. Benchmark `fp16` and `bf16` via `benchmark_roofline` and verify parity against MPS/CPU via `verify_numerical_parity`.

### 4. Fuse Custom Multi-Op Bottlenecks with `mx.fast.metal_kernel`

When `GroupNorm + SiLU + FiLM` or custom stencils remain bandwidth-bound across DRAM round-trips:

1. Align channel counts to multiples of `32` so Metal `simdgroup_matrix` (`8x8`) tiles execute without tail-padding divergence.
2. Write a single-pass threadgroup-memory kernel via `mx.fast.metal_kernel` that computes group mean/variance via `simd_sum`, normalizes in registers, applies `FiLM` `(1 + gamma) * h + beta`, and applies `SiLU` before writing to device memory once.
3. Validate correctness and speedup with `bench_custom_metal_kernel` before integrating into production code.

### 5. Wake the 16-Core ANE via Core ML Dispatch & Bandwidth-Gated Co-Execution

On Apple Silicon, leaving workloads purely on MPS/MLX leaves the 16-core Apple Neural Engine idle (`references/coreml-ane-dispatch.md`):

1. Refactor static-shape dense or attention/backbone blocks to 4D `BC1S` (`[B, C, 1, H*W]`) tensors using `nn.Conv2d(..., kernel_size=1)` instead of `nn.Linear`, rewrite 5D `GroupNorm` into strictly 4D `[B, G, C//G, H*W]` with `rsqrt`, and pre-fold step-invariant FiLM tables.
2. Export candidate subgraphs with `coremltools` (`compute_precision=ct.precision.FLOAT16`, `compute_units=ct.ComputeUnit.CPU_AND_NE`) and run `profile_ane_placement` to verify `0` `linear` ops and `0` 5D reshapes in the MIL graph.
3. Gate **Pure-4D ANE vs. GPU+ANE Co-Execution** by unified memory bandwidth (`references/coreml-ane-dispatch.md`): on base `120-153 GB/s` chips when active feature maps exceed `0.5 * SLC`, dedicated **Pure-4D 16-Core ANE (`CPU_AND_NE`)** beats `ANE + GPU` co-execution by avoiding `~30%-40%` shared-DRAM bus contention; use ETA-gated `ANE + MLX` co-execution only when tensors fit inside SLC or on `>= 273 GB/s` Pro/Max/Ultra tiers.
4. Apply chip-generation routing (`references/m4-vs-m5-roofline.md`): prioritize Core ML ANE offload on M1-M4 (`Apple7`-`Apple9`), and prioritize Metal 4 / MLX GPU tensor-op fusion on M5 (`Apple10`, where per-core GPU Neural Accelerators deliver 3x-4x higher FP16/INT8 matrix throughput directly inside GPU shaders).

## Gotchas

- **Sandboxed coding agents hide `IOAccelerator`**: Subprocesses launched inside Seatbelt sandboxes report `torch.backends.mps.is_available() == False` and can abort `import mlx.core` if unguarded. Guard `mlx` imports behind hardware checks and use the user-space `apple-silicon-accel` MCP tools for real hardware execution.
- **`float64` crashes or falls back on Metal**: Neither MPS nor Metal natively accelerates `float64`. Cast NumPy `float64` arrays to `float32` at dataset boundaries before device transfer.
- **Thermal throttling skews MacBook Air benchmarks**: Passive-cooled MacBook Air models throttle sustained multi-minute runs when `thermalState >= 2` (`serious` / `critical`). Check `probe_silicon_roofline` before comparing runs and use isolated warm-up + steady-state windows.
- **Dynamic shapes kill ANE compilation**: Variable spatial sizes or dynamic boolean masks force Core ML off the ANE onto CPU/GPU. Bucket shapes to fixed tiles (such as `256x256` or `512x512`) and replace boolean indexing with static `where` or additive masks.
