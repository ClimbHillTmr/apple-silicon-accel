# M1-M4 (`Apple7`-`Apple9`) vs. M5 (`Apple10`) Roofline Routing

## 1. Architectural Shift in M5 (`Apple10`)

- **M1-M4 (`Apple7`-`Apple9`)**: Matrix throughput on the GPU relies on standard ALU `simdgroup_matrix` instructions (~4.3-4.6 TFLOPS FP32 / ~8.6-9.2 TFLOPS FP16 on a 10-core M4 GPU), while the separate 16-core ANE holds ~38 TOPS INT8 / ~19 TFLOPS FP16. Reaching maximum single-chip throughput on M1-M4 requires **GPU + ANE co-execution** plus strict memory-bandwidth fusion (`120 GB/s` on base M4 up to `546 GB/s` on M4 Max).
- **M5 (`Apple10`)**: Introduces dedicated **Neural Accelerators inside every GPU core** exposed via Metal 4 Tensor APIs and MLX matrix primitives (~3.5x-4x higher GPU AI matrix throughput per core) alongside higher unified memory bandwidth (`153 GB/s` base M5 up to `1.1+ TB/s` on Ultra configurations).

## 2. Routing Matrix by Chip Generation

| Workload Bottleneck | M1 - M4 (`Apple7`-`Apple9`) Priority | M5 (`Apple10`) Priority |
| :--- | :--- | :--- |
| Memory-bandwidth bound (`GroupNorm`, `SiLU`, small `3x3 Conv`) | Fuse ops in MLX `mx.compile` + `mx.fast.metal_kernel`; size batch to SLC | Same: eliminate DRAM round-trips first; leverage higher unified bandwidth |
| Dense `1x1 Conv` / Attention / DiT blocks (`fp16`) | Offload static-shape backbone to 16-core ANE via Core ML (`CPU_AND_NE`) or split across GPU + ANE | Keep directly inside MLX / Metal 4 GPU Tensor ops on in-core Neural Accelerators (zero Core ML bridge overhead) |
| High-precision physics / PDE / anchor projection (`fp32`) | Run in `fp32` on Metal GPU (MLX or contiguous MPS) | Run in `fp32` on Metal GPU while keeping learned prior evaluation in `fp16`/`bf16` Tensor ops |
