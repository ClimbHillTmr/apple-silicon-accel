# Core ML Apple Neural Engine (ANE) Dispatch & Co-Execution

## 1. ANE Hardware Constraints

The 16-core Apple Neural Engine is a fixed-function FP16/INT8 convolution and matrix engine separate from the Metal GPU:

- Prefers 4D tensors in `[B, C, 1, S]` layout where `C` is aligned to multiples of `32` (or `64`) and `S` (`H * W`) is aligned to multiples of `16` or `32`.
- Executes `nn.Conv2d(..., kernel_size=1)` natively at peak TOPS, whereas arbitrary rank-3 `nn.Linear` or unaligned `einsum` patterns can spill to GPU or CPU.
- Rejects `float64`, dynamic shapes, in-place slice mutations, and data-dependent control flow (`nonzero`, boolean scatter).

## 2. Rewriting PyTorch Subgraphs for ANE Residency

1. Replace `nn.Linear(in_dim, out_dim)` on spatial tokens with `nn.Conv2d(in_dim, out_dim, kernel_size=1)`.
2. Replace `LayerNorm` / `GroupNorm` edge cases that fall back to CPU with tested `BC1S` channel normalization idioms, and verify placement using `profile_ane_placement`.
3. Export with explicit fixed `ct.TensorType(shape=(B, C, H, W), dtype=np.float16)` and `compute_units=ct.ComputeUnit.ALL` (comparing latency against `CPU_AND_NE` and `CPU_AND_GPU`).

## 3. Heterogeneous GPU + ANE Pipeline

For iterative scientific or diffusion solvers:

- **ANE**: Heavy static-shape `fp16` denoiser / velocity-field backbone evaluation.
- **Metal GPU / MLX**: ODE solver step (`fp32` state accumulation), FFT / spectral physics operators, hard measurement anchor projection, and RNG noise draws.
- Zero-copy Unified Memory eliminates PCIe transfer bottlenecks between the two engines when double-buffered across draws or tiles.
