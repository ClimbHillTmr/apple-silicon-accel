# M1-M4 (`Apple7`-`Apple9`) vs. M5 (`Apple10`) Roofline Routing

## 1. Architectural Shift in M5 (`Apple10`) & Metal 4.1 Native FP8

- **M1-M4 (`Apple7`-`Apple9`)**: Matrix throughput on the GPU relies on standard ALU `simdgroup_matrix` instructions (~4.3-4.6 TFLOPS FP32 / ~8.6-9.2 TFLOPS FP16 on a 10-core M4 GPU), while the separate 16-core ANE holds ~38 TOPS INT8 / ~19 TFLOPS FP16. Reaching maximum single-chip throughput on M1-M4 requires **bandwidth-gated Pure-4D ANE or GPU + ANE co-execution** plus strict memory-bandwidth fusion (`120 GB/s` on base M4 up to `546 GB/s` on M4 Max).
- **M5 / M5 Pro / Max / Ultra (`Apple10`)**: Introduces dedicated **Neural Accelerators inside every GPU core** exposed via Metal 4 Tensor APIs and MLX matrix primitives (~3.5x-4x higher GPU AI matrix throughput per core) alongside higher unified memory bandwidth (`153.6 GB/s` base M5, `307.2 GB/s` M5 Pro, up to `1.2+ TB/s` on Ultra configurations).
- **M5 Pro on `macOS 27+` (Metal 4.1 Native FP8)**: Running **M5 / M5 Pro (`Apple10`) on `macOS 27+`** unlocks **Metal 4.1 native hardware FP8** tensor execution directly on the per-core GPU Neural Accelerators (alongside FP16, BF16, and INT8 shader tensor ops), eliminating FP8-to-FP16 software dequantization overhead on bandwidth- and compute-intensive transformer, DiT, and flow-matching blocks.

## 2. Routing Matrix by Chip Generation

| Workload Bottleneck | M1 - M4 (`Apple7`-`Apple9`) Priority | M5 / M5 Pro (`Apple10`) Priority |
| :--- | :--- | :--- |
| Memory-bandwidth bound (`GroupNorm`, `SiLU`, small `3x3 Conv`) | Fuse ops in MLX `mx.compile` + `mx.fast.metal_kernel`; size batch to SLC | Same: eliminate DRAM round-trips first; leverage higher unified bandwidth |
| Dense `1x1 Conv` / Attention / DiT blocks (`fp16` / `fp8`) | Offload static-shape backbone to 16-core ANE via Core ML (`CPU_AND_NE`) or split across GPU + ANE (`>= 200 GB/s`) | Keep directly inside MLX / Metal 4.1 GPU Tensor ops on in-core Neural Accelerators (native FP8 on `macOS 27+`; zero Core ML bridge overhead) |
| PyTorch `2.16+` Native Metal Attention / FFT / `layer_norm` bwd | Run directly on MPS (`~2.07x` Attention on M3 Ultra, `~2.27x` r2c FFT, `~3.45x` `layer_norm` bwd) or MLX | Run directly on MPS (`~2.44x` Attention on M5 Pro) or MLX `mx.compile` |
| High-precision physics / PDE / anchor projection (`fp32`) | Run in `fp32` on Metal GPU (MLX or contiguous MPS) | Run in `fp32` on Metal GPU while keeping learned prior evaluation in `fp16`/`bf16`/`fp8` Tensor ops |

## 3. PyTorch 2.16 & MLX 0.33.0 Runtime Stack Notes

- **PyTorch `2.16+` Native Metal Gains**: Attention (`~2.44x` on M5 Pro, `~2.07x` on M3 Ultra), FFT (`r2c ~2.27x`, `c2c ~1.64x`), `layer_norm` backward (`~3.45x`), and `LSTM` execute via native Metal kernels without needing CPU fallback; U-Net upsample forward layout regression (`~5.6x` vs `2.13`) is resolved. Core traps (`MPS001` sliced-weight strides, `MPS002` `GroupNorm + channels_last`, `MPS003` small-model `bf16` autocast, `MPS004` syncs, `MPS005` `float64`) still require active guarding.
- **MLX `0.33.0` (`2026-12-17`)**:
  - Set `MLX_ENABLE_INT8_QMM=1` to enable accelerated INT8 quantized matrix multiplication (`quantized_matmul`) kernels.
  - Prebuilt PyPI wheels for `mlx >= 0.33.0` require **`macOS 15+` and `Python 3.11+`** (`Python 3.10` or `macOS 14` environments resolve to `mlx <= 0.32.5`).
  - Breaking indexing change (MLX Issue `#5203`): slice-separated advanced indexing in `mx.array.__setitem__` (for example `arr[idx_a, :, idx_b] = rhs`) now orders advanced-indexed dimensions **first** on the RHS (matching NumPy) and raises `ValueError: [broadcast_shapes]` on legacy axis-ordered RHS shapes.
