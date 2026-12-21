# Changelog

All notable changes to **`apple-silicon-accel`** are documented in this file.

The format follows [Keep a Changelog], and this project adheres to Semantic Versioning (`SemVer`).

## [0.1.0] - 2026-12-20

### Added

- **Dual-Engine Architecture (`SKILL.md` + User-Space `FastMCP` Server)**:
  - Reusable 5-stage Apple Silicon Roofline Agent Skill (`skills/apple-silicon-accel/SKILL.md`, `<500` lines) with 4 hardware domain manuals (`pytorch-mps-traps.md`, `mlx-compile-and-metal.md`, `coreml-ane-dispatch.md`, `m4-vs-m5-roofline.md`).
  - User-space `apple-silicon-accel-mcp` daemon (`stdio`, `streamable-http`, `sse`, and `--dump-probe`) bypassing macOS Seatbelt `IOAccelerator` / `ANECompilerService` sandbox blocks.
- **6 Fail-Closed FastMCP Diagnostic & Acceleration Tools**:
  1. `probe_silicon_roofline`: M1–M5 (`Apple7`–`Apple10`) chip Roofline table, GPU/ANE core counts, `NSProcessInfo.thermalState` throttling probe, SLC micro-batch sizer, and Unified-Memory SLC/DRAM co-execution contention gate.
  2. `audit_pytorch_mps_traps` & **`guard_mps_runtime` (1-Line PyTorch Runtime Hook)**: Static AST + live `TorchFunctionMode` forward-pass interceptor catching cross-file / third-party sliced-weight outer-stride corruption (`MPS001`, with optional `auto_fix_contiguous=True` on-the-fly hot-healing), `GroupNorm + channels_last` layout thrashing (`MPS002`), `bfloat16 autocast` cast ping-pong (`MPS003`), inner-forward `.item()`/`.cpu()`/`bool(tensor)`/`nonzero` sync stalls (`MPS004`), `float64` (`MPS005`), non-32-aligned SIMD channels (`SIMD001`), and `Linear -> 1x1 Conv2d` ANE candidates (`ANE001`).
  3. `verify_numerical_parity`: Deterministic CPU `float32` numerical parity gate (`.npy`/`.npz` or live Python entrypoints) with per-channel RMSE and first-divergent coordinate localization.
  4. `benchmark_roofline`: Warmed-up isolated subprocess Roofline profiler across CPU, PyTorch MPS, and MLX (`mx.compile`).
  5. `profile_ane_placement`: Static ANE readiness analyzer, `torch.jit.trace` / `torch.export` Core ML FP16 MIL op histogram extractor, CPU `float32` parity check, live `MLComputePlan` residency inspector, and automated SLC/DRAM bandwidth co-execution recommender (`pure_ane_cpu_and_ne` vs. `eta_gated_ane_plus_gpu` vs. `m5_gpu_neural_accelerators`).
  6. `bench_custom_metal_kernel`: Isolated `mx.fast.metal_kernel` MSL JIT parity + effective memory bandwidth runner.
- **Empirical M4 Hardware Validation & Unified-Memory Bandwidth Contention Law**:
  - Proven `3.57×` (`Heun`, `73.95 s -> 20.74 s`, `2.49 TFLOP/s`) and `6.76×` (`AB2`, `73.95 s -> 10.94 s`, `2.51 TFLOP/s`) zero-retraining speedup over PyTorch MPS `fp32` (`16.65×–31.58×` over CPU `fp32`) on a fanless M4 MacBook Air (`120 GB/s`, `12 MiB` SLC) reconstructing real `512×512` Bruker AFM scans with `0.0 nm` hard-anchor error.
  - Quantified and codified the `+41%` ANE packet slowdown (`1,367 ms -> 1,925 ms/pkt`) caused by concurrent Metal GPU DRAM contention when active feature maps exceed `0.5 × SLC` on `< 200 GB/s` base memory buses.
- **Release Quality, CI Matrix & OIDC PyPI Publishing**:
  - PEP 561 `py.typed` typing marker, `CITATION.cff` (`v1.2.0`), bilingual (English + Simplified Chinese) documentation, 4-job GitHub Actions CI matrix (`ci.yml`), and OIDC Trusted Publishing workflow (`release.yml` with PEP 740 build provenance attestations and automatic `CHANGELOG.md` GitHub Release asset attachment).
