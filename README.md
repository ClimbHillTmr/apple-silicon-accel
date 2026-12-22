# apple-silicon-accel

**Agent Skill + User-Space FastMCP Server + 1-Line PyTorch Runtime Guard for Roofline-Guided MPS, MLX, Metal Shader & 16-Core ANE Acceleration on Apple Silicon (M1–M5)**

`v0.1.0` · `Python 3.10–3.13` · `MIT License` · `PEP 561 Typed` · [English](#english) | [简体中文](#简体中文)

---

<a id="english"></a>

## Overview

Porting CUDA-centric PyTorch, scientific computing, computer vision, or diffusion/flow-matching workloads to Apple Silicon routinely stalls at **10%–15% of the chip's physical Roofline**—or silently corrupts activations by `O(1)` without raising a single warning.

**`apple-silicon-accel`** combines three tightly integrated layers in one zero-bloat repository:

1. **One-Line Python Runtime Guard (`guard_mps_runtime`)**: Works standalone in any PyTorch project (with or without an AI agent). Wraps any third-party `nn.Module` (`diffusers`, `timm`, custom research repos) via `TorchFunctionMode` + submodule hooks to dynamically intercept cross-file sliced-weight outer-stride corruptions (`MPS001`), `GroupNorm + channels_last` layout thrashing (`MPS002`), inner-forward `.item()`/`.cpu()`/`bool(tensor)` sync stalls (`MPS004`), and `float64` promotions (`MPS005`)—with optional `auto_fix_contiguous=True` hot-healing and automatic PyTorch `>= 2.16` version gating.
2. **Reusable Agent Skill (`skills/apple-silicon-accel/SKILL.md` + `references/*.md`)**: Teaches coding agents a 5-stage Apple Silicon Roofline playbook—eliminating PyTorch MPS traps, fusing bandwidth-bound loops in native MLX (`mx.compile` + `mx.fast.metal_kernel`), rewriting 5D `GroupNorm`/`Linear` bottlenecks into **Pure-4D Core ML 16-Core ANE** graphs, and gating `ANE` vs. `ANE + GPU` co-execution by Unified Memory bandwidth.
3. **User-Space `FastMCP` Daemon (`apple-silicon-accel-mcp`)**: Runs directly in macOS user space—outside coding-agent Seatbelt sandboxes (`sandbox-exec`) that block `IOAccelerator` and `ANECompilerService`—exposing **6 fail-closed hardware diagnostic, parity, and Roofline benchmarking tools**.

| Approach | Hardware Visibility in Agent Sandboxes | Catches Cross-File Dynamic `MPS001` Stride Bugs | Enforces CPU `fp32` Numerical Parity |
| :--- | :---: | :---: | :---: |
| **Static `SKILL.md` Only** ("Brain without Hands") | Blocked (`mps_available == False`, `mlx` aborts) | No | Manual / Ad-hoc |
| **Raw Profiler MCP Only** ("Hands without Brain") | Full Metal GPU + 16-Core ANE | No (applies counterproductive CUDA habits) | No |
| **`apple-silicon-accel` (Runtime Guard + Skill + MCP)** | **Full Metal GPU + 16-Core ANE + Thermal Sensor** | **Yes (Static AST + Live `guard_mps_runtime` Hook)** | **Fail-Closed (`PASS` / `FAIL` / `BLOCKED`)** |

## Verified M4 Hardware Benchmark (`512×512` Scientific Flow-Matching U-Net)

Measured end-to-end on a fanless **Apple M4 MacBook Air (`Mac16,12`, 10-core GPU, 16-core ANE, `120 GB/s` LPDDR5X, `12 MiB` SLC)** reconstructing real `512×512` Bruker AFM topography (`16` ensemble draws × `16` ODE steps, **zero retraining**, strict `0.0 nm` hard-anchor error):

| Backend & Optimization Stage | ODE Solver (`NFE`) | Total Wall Time | Per-Draw Latency | Effective Throughput | Speedup vs. MPS `fp32` | Speedup vs. CPU `fp32` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch CPU `fp32` (scaled from `32 NFE`) | Heun (`512`) | `~345.35 s` | `21,584 ms` | `0.15 TFLOP/s` | `0.21×` | `1.00×` |
| Baseline PyTorch MPS `fp32` | Heun (`512`) | `73.95 s` | `4,622 ms` | `0.70 TFLOP/s` | `1.00×` | `4.67×` |
| Zero-Sync PyTorch MPS `fp16` (`MPS004` cleared, `B=2`) | Heun (`512`) | `63.85 s` | `3,991 ms` | `0.81 TFLOP/s` | `1.16×` | `5.41×` |
| Native MLX `fp16` (`mx.compile` + folded-FiLM `fast::GN`) | Heun (`512`) | `55.36 s` | `3,460 ms` | `0.93 TFLOP/s` | `1.34×` | `6.24×` |
| Hetero `16-Core ANE + MLX GPU` (`fp16`, work-stealing) | Heun (`512`) | `26.36 s` | `1,648 ms` | `1.96 TFLOP/s` | `2.81×` | `13.10×` |
| **Pure-4D Core ML 16-Core ANE (`CPU_AND_NE`, `0` 5D ops)** | **Heun (`512`)** | **`20.74 s`** | **`1,296 ms`** | **`2.49 TFLOP/s`** | **`3.57×`** | **`16.65×`** |
| Native MLX `fp16` (`mx.compile` + folded-FiLM `fast::GN`) | AB2 (`272`) | `27.99 s` | `1,750 ms` | `0.98 TFLOP/s` | `2.64×` | `12.34×` |
| Hetero `16-Core ANE + MLX GPU` (ETA Straggler Guard `12:4`) | AB2 (`272`) | `11.55 s` | `722 ms` | `2.37 TFLOP/s` | `6.40×` | `29.89×` |
| **Pure-4D Core ML 16-Core ANE (`CPU_AND_NE`, `0` 5D ops)** | **AB2 (`272`)** | **`10.94 s`** | **`683 ms`** | **`2.51 TFLOP/s`** | **`6.76×`** | **`31.58×`** |

### Key Architectural Discovery: The Unified-Memory SLC & DRAM Contention Law

Why does **dedicated Pure-4D 16-Core ANE (`10.94 s`)** beat **`ANE + MLX GPU` co-execution (`11.55 s`)** even after real-time ETA straggler gating converges the queue split to `ANE=12, GPU=4`?

- **Solo 16-Core ANE**: `8` packets (`B=2`) finish in `10,935 ms` → **`1,367 ms/packet`**.
- **Concurrent `ANE=12 + MLX GPU=4`**: `6` ANE packets take `11,553 ms` → **`1,925 ms/packet` (`+41%` per-packet slowdown)**.
- **Physical Cause & Automated Gate**: Once active feature maps (`~25 MiB` at `512×512`) spill past `0.5 × SLC` (`6 MiB` on base M4), waking a bandwidth-bound Metal GPU worker (`0.98 TFLOP/s`) thrashes the shared `12 MiB` SLC and steals `~30%–40%` of the shared `120 GB/s` LPDDR5X bus from the `2.51 TFLOP/s` ANE. Both `probe_silicon_roofline` and `profile_ane_placement` enforce this `200 GB/s` / `0.5 × SLC` gate automatically (`pure_ane_cpu_and_ne` vs. `eta_gated_ane_plus_gpu` vs. `m5_gpu_neural_accelerators`).

## Highlighted Defense: 1-Line Runtime Guard (`guard_mps_runtime`) & `MPS001` Stride Trap

Slicing a `Conv2d` weight tensor along input channels—such as `w_dyn = self.stem.weight[:, 1:, :, :]` on a `(24, 5, 3, 3)` stem—creates a view of shape `(24, 4, 3, 3)` whose **outer channel stride remains `45` instead of `36`**. Certain PyTorch MPS convolution paths read `24 × 36` contiguous elements starting from `w_dyn.data_ptr()`:

- Output channel `o = 0` matches CPU `float32` to `0.0` error (defeating single-channel spot checks).
- Output channels `o = 1..23` read weights phase-shifted by `9 × o` elements, silently producing finite `O(1)` corrupted activations.
- **One-Line Runtime Interception & Hot-Healing**: Attach `guard_mps_runtime(model)` around any third-party `forward()` call to catch cross-file dynamic `MPS001` weight strides, `GroupNorm + channels_last` (`MPS002`), implicit `.item()` / `.cpu()` / `bool(t)` syncs (`MPS004`), and `float64` promotions (`MPS005`):

```python
from apple_silicon_accel_mcp import guard_mps_runtime

# 1. Fail-closed runtime guard (raises MpsRuntimeTrapError on dynamic MPS001; audits MPS002/004/005)
with guard_mps_runtime(model) as guard:
    out = model(x)
print(guard.summary())

# 2. Hot-heal uneditable third-party Conv/Linear sliced weights on the fly (.contiguous())
with guard_mps_runtime(model, auto_fix_contiguous=True) as guard:
    out = model(x)
```

## PyTorch 2.16, Metal 4.1 Native FP8 & MLX 0.33.0 Version-Gated Stack Support

Both `audit_pytorch_mps_traps` and `guard_mps_runtime` parse `torch.__version__` (`_parse_torch_version`, supporting `dev`/`rc` suffixes) to gate pre-`2.16` hazards while keeping unpatched core guards fail-closed across `PyTorch 2.7.x` through `2.16+`:

- **PyTorch `2.16+` Version-Gated Native Metal & Bug-Fix Rules (`MPS006`–`MPS010`)**:
  - `native_metal_in_torch="2.16"` (`MPS006`): Attention (`~2.44×` on M5 Pro / `~2.07×` on M3 Ultra), FFT (`r2c ~2.27×`, `c2c ~1.64×`), `layer_norm` backward (`~3.45×`), and `LSTM` run natively on Metal without triggering off-MPS or CPU-fallback warnings in `2.16+`.
  - `fixed_in_torch="2.16"` (`MPS007`–`MPS010`): U-Net upsample forward layout regression (`~5.6×` slowdown vs `2.13`) resolved; stride-1 `max_pool2d` now properly propagates `NaN` (silent `NaN`-swallowing alert gated to `< 2.16`); `torch.use_deterministic_algorithms(True)` now covers MPS `scatter_reduce`, `index_reduce`, and `grid_sample` / `interpolate` / pooling backward; 64-bit reduction indexing restored for large tensors (`norm` / `std` / `var`, `linalg.cross`).
  - **TorchScript Removal**: PyTorch `2.16` removed `torch.jit.*` frontends (`trace` / `script`); `profile_ane_placement` uses `torch.export` as its primary Core ML AOT export path (retaining automatic fallback for legacy `<= 2.7` environments), and JIT execution should use `torch.compile`.
  - **Unconditional Core Guards Retained Across All Versions**: `MPS001` (sliced-weight stride corruption & `.contiguous()` hot-healing), `MPS002` (`GroupNorm + channels_last`), `MPS003` (small/medium-model `bfloat16` autocast overhead), `MPS004` (host-device sync stalls), SLC working-set micro-batching, and `MPS005` (no native `float64`).
- **M5 Pro on `macOS 27+` (Metal 4.1 Native FP8)**: On `Apple10` GPUs (M5 / M5 Pro per-core Neural Accelerators) running `macOS 27+`, Metal 4.1 unlocks native hardware **FP8** tensor execution alongside FP16/BF16/INT8 shader tensor ops.
- **MLX `0.33.0` (`2026-12-17`)**:
  - Export `MLX_ENABLE_INT8_QMM=1` to enable accelerated INT8 quantized matrix multiplication (`quantized_matmul`) kernels.
  - Prebuilt PyPI wheels for `mlx >= 0.33.0` require **`macOS 15+` and `Python 3.11+`** (`Python 3.10` or `macOS 14` environments resolve to `mlx <= 0.32.5`).
  - Breaking indexing change (MLX Issue `#5203`): slice-separated advanced indexing in `mx.array.__setitem__` (e.g., `arr[idx_a, :, idx_b] = rhs`) now requires **advanced-dim-first** RHS shapes (matching NumPy) and raises `ValueError: [broadcast_shapes]` on legacy axis-ordered RHS tensors.

## The 6 Core FastMCP Tools

| Tool | Capabilities | Fail-Closed Contract |
| :--- | :--- | :--- |
| `probe_silicon_roofline` | Detects M1–M5 (`Apple7`–`Apple10`) Roofline specs, P/E/GPU/ANE cores, SLC cache, `NSProcessInfo.thermalState`, Seatbelt `IOAccelerator` blocks, SLC micro-batch size, and Unified-Memory co-execution gate. | Probes `mlx` in an isolated subprocess to survive Seatbelt `SIGABRT`; never guesses hardware availability. |
| `audit_pytorch_mps_traps` | Static AST + optional live `guard_mps_runtime` forward-pass audit (`runtime_entrypoint`) for `MPS001`–`MPS005`, version-gated `< 2.16` `MPS006`–`MPS010`, `SIMD001`, and `ANE001`. | Returns `status: "FAIL"` immediately on any static or dynamic `CRITICAL` silent-corruption hazard (`MPS001`). |
| `verify_numerical_parity` | Compares `.npy`/`.npz` tensors or live Python entrypoints across MPS/MLX/Core ML against deterministic CPU `float32` (RMSE, max abs error, cosine similarity, per-channel divergence, first failing index). | Immediately fails on `NaN`/`Inf`, shape drift, or tolerance breach; returns `BLOCKED` (never fake `PASS`) when hardware is absent. |
| `benchmark_roofline` | Benchmarks CPU, PyTorch MPS (`fp32`/`fp16`), and MLX (`mx.compile` `fp16`/`bf16`) in isolated warmed-up subprocesses with achieved TFLOP/s, GB/s, arithmetic intensity, and thermal state. | Enforces full command-queue synchronization (`torch.mps.synchronize()`, `mx.eval`) on every timed iteration. |
| `profile_ane_placement` | Static ANE readiness audit + live `coremltools` FP16 `.mlpackage` export (`torch.export`, with legacy `<=2.7` fallback), MIL op histogram, FP16 vs. CPU `fp32` RMSE, `MLComputePlan` device residency, and SLC/DRAM bandwidth co-execution recommendation. | Distinguishes Seatbelt `SANDBOX_CPU_ONLY` and missing `coremltools` (`BLOCKED`) from genuine hardware `CPU` fallbacks. |
| `bench_custom_metal_kernel` | Compiles an `mx.fast.metal_kernel` MSL shader in an isolated worker, checks numerical parity against `def reference(*inputs)`, and measures effective memory bandwidth (GB/s) and speedup. | Refuses to report speedup metrics whenever `RMSE` or `max_abs_err` breaches parity tolerance. |

## Repository Layout

```text
apple-silicon-accel/
├── .github/workflows/
│   ├── ci.yml                               # Linux + Apple Silicon (macos-15, Py 3.10-3.13) CI matrix
│   └── release.yml                          # OIDC Trusted Publishing (PyPI + PEP 740 attestations + GitHub Release)
├── CHANGELOG.md                             # Keep-a-Changelog release notes
├── CITATION.cff                             # CFF 1.2.0 GitHub & Zenodo citation metadata
├── MANIFEST.in                              # Source distribution packaging rules
├── pyproject.toml                           # PEP 621 package & CLI (`apple-silicon-accel-mcp`)
├── skills/
│   └── apple-silicon-accel/
│       ├── SKILL.md                         # 5-stage Apple Silicon Roofline workflow (<500 lines)
│       └── references/
│           ├── pytorch-mps-traps.md         # MPS001-MPS010 traps, PyTorch 2.16 gates & guard_mps_runtime
│           ├── mlx-compile-and-metal.md     # Zero-copy NCHW->NHWC, mx.compile, MSL & MLX 0.33.0 notes
│           ├── coreml-ane-dispatch.md       # Pure-4D BC1S ANE rewrites, torch.export & DRAM contention law
│           └── m4-vs-m5-roofline.md         # M1-M4 (Apple7-Apple9) vs. M5 (Apple10 & Metal 4.1 native FP8)
├── src/
│   └── apple_silicon_accel_mcp/
│       ├── py.typed                         # PEP 561 inline type-checking marker
│       ├── server.py                        # FastMCP server (stdio / streamable-http / sse / --dump-probe)
│       ├── hardware.py                      # sysctl + ioreg AGX + thermal sensor + co-execution bandwidth gate
│       ├── ast_auditor.py                   # Static AST + version-gated MPS rule catalog + runtime hook auditor
│       ├── runtime_guard.py                 # 1-line PyTorch TorchFunctionMode hook (`guard_mps_runtime`)
│       ├── parity_gate.py                   # Fail-closed CPU fp32 parity gate & divergence locator
│       ├── roofline_bench.py                # Isolated warm-up subprocess Roofline profiler
│       ├── ane_inspector.py                 # Static ANE audit + torch.export MIL histogram + MLComputePlan
│       └── metal_kernel_bench.py            # Isolated mx.fast.metal_kernel JIT parity & bandwidth runner
└── tests/
    ├── test_mps_stride_trap_regression.py   # Regression suite for the MPS sliced-weight outer-stride trap
    ├── test_runtime_guard.py                # Live PyTorch forward-hook tests (MPS001/002/004/005 + hot-heal)
    ├── test_torch_216_version_gating.py     # PyTorch <2.16 vs >=2.16 mock gates & MPS 2.16+ hardware smoke tests
    ├── test_mcp_tools_mvp.py                # Unit & integration suite across all 6 FastMCP tools & bandwidth gates
    └── test_release_contracts.py            # Version sync, SKILL.md budget, PEP 561, CHANGELOG & CI/OIDC contracts
```

## Quickstart

### 1. Install via `uv` or `pip`

```bash
git clone <your-repo-clone-url> apple-silicon-accel
cd apple-silicon-accel

# Core MCP server + dev test suite
uv venv && uv pip install -e ".[dev]"

# Full Apple Silicon acceleration stack (PyTorch MPS + MLX + Core ML ANE)
uv pip install -e ".[torch,mlx,coreml,dev]"

# Run a live hardware Roofline & thermal probe
uv run apple-silicon-accel-mcp --dump-probe
```

### 2. Register with Your Coding Agent (User-Space `stdio`)

Add to `claude_desktop_config.json`, `.mcp.json`, Cursor, Gemini CLI / Gemini for Mac, or Antigravity:

```json
{
  "mcpServers": {
    "apple-silicon-accel": {
      "command": "uv",
      "args": [
        "--directory",
        "/ABSOLUTE/PATH/TO/apple-silicon-accel",
        "run",
        "apple-silicon-accel-mcp"
      ]
    }
  }
}
```

### 3. Install the Agent Skill (`SKILL.md`)

- **Claude Code / Codex / Open Skills CLI**:
  ```bash
  mkdir -p ~/.claude/skills
  ln -s /ABSOLUTE/PATH/TO/apple-silicon-accel/skills/apple-silicon-accel ~/.claude/skills/apple-silicon-accel
  ```
- **Gemini Skills**: Import `skills/apple-silicon-accel/`.

### 4. Run Linter & Regression Suite

```bash
uv run ruff check src tests
uv run pytest -v
```

---

<a id="简体中文"></a>

## 中文说明（`apple-silicon-accel`）

将面向 CUDA 编写的 PyTorch、科学计算、视觉或扩散/流匹配模型直接搬到 Apple Silicon（M1–M5）上运行时，有效吞吐通常停留在芯片物理 Roofline 的 **10%–15%**，甚至会因张量步幅契约差异产生无报错的 `O(1)` 静默数值污染。

**`apple-silicon-accel`** 采用**「一行 Python 运行时守卫 `guard_mps_runtime` + 领域加速技能 `SKILL.md` + macOS 用户态 `FastMCP` 探针服务」**三位一体架构：

- **无需 Agent 也能一行代码拦截第三方库动态陷阱（`guard_mps_runtime`）**：基于 `TorchFunctionMode` 与子模块前向 Hook，在真实 `forward()` 执行期动态捕获跨文件切片卷积/线性层权重的非连续步幅（`MPS001`，支持 `auto_fix_contiguous=True` 实时热修复）、`GroupNorm + channels_last` 布局抖动（`MPS002`）、前向内 `.item()` / `.cpu()` / `bool(tensor)` 隐式同步（`MPS004`）与 `float64` 转型（`MPS005`），并内置 `PyTorch >= 2.16` 自动版本门控。
- **破除沙箱硬件盲区**：运行在 macOS Seatbelt 沙箱（`sandbox-exec`）内的编程 Agent 被拦截了 `IOAccelerator` 与 `ANECompilerService` 句柄（沙箱内 `mps_available` 恒为 `False`、`mlx` 无法初始化 Metal 设备）。部署在用户态的 `apple-silicon-accel-mcp` 拥有完整的 Metal GPU、16 核 ANE 与热节流传感器权限。
- **内置硬件物理判据与 Fail-Closed 门禁**：任何优化必须先通过确定性 CPU `float32` 数值等价门禁（`verify_numerical_parity`），并内置经 M4 真机实测标定的**统一内存 SLC/DRAM 带宽争用自动门控**。

```python
from apple_silicon_accel_mcp import guard_mps_runtime

# 一行挂载：真实 forward 期间拦截跨文件动态 MPS001 步幅污染与隐式同步陷阱
with guard_mps_runtime(model) as guard:
    out = model(x)

# 或对不可修改的第三方库（如 diffusers / timm）开启实时 .contiguous() 热修复
with guard_mps_runtime(model, auto_fix_contiguous=True) as guard:
    out = model(x)
```

### M4 真机实测加速瀑布表（`512×512` 真实 Bruker AFM 流匹配重建，零重训）

测试机型：无风扇 **Apple M4 MacBook Air（`Mac16,12`，10 核 GPU + 16 核 ANE，`120 GB/s` 统一内存，`12 MiB` SLC）**，`16` 条样本 × `16` 步 ODE，硬锚点残差严格 `0.0 nm`：

| 后端与优化阶段 | 求解器 (`NFE`) | 总耗时 | 单样本耗时 | 有效算力 | 相比 MPS `fp32` 加速比 | 相比 CPU `fp32` 加速比 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch CPU `fp32`（由 `32 NFE` 折算） | Heun (`512`) | `~345.35 s` | `21,584 ms` | `0.15 TFLOP/s` | `0.21×` | `1.00×` |
| 原始 PyTorch MPS `fp32` 基线 | Heun (`512`) | `73.95 s` | `4,622 ms` | `0.70 TFLOP/s` | `1.00×` | `4.67×` |
| 零同步 PyTorch MPS `fp16`（清除 `MPS004`，`B=2`） | Heun (`512`) | `63.85 s` | `3,991 ms` | `0.81 TFLOP/s` | `1.16×` | `5.41×` |
| 原生 MLX `fp16`（`mx.compile` + FiLM 预折叠 `fast::GN`） | Heun (`512`) | `55.36 s` | `3,460 ms` | `0.93 TFLOP/s` | `1.34×` | `6.24×` |
| `16 核 ANE + MLX GPU` 异构并发（动态窃取） | Heun (`512`) | `26.36 s` | `1,648 ms` | `1.96 TFLOP/s` | `2.81×` | `13.10×` |
| **纯 4D Core ML 16 核 ANE（`CPU_AND_NE`，零 5D 算子）** | **Heun (`512`)** | **`20.74 s`** | **`1,296 ms`** | **`2.49 TFLOP/s`** | **`3.57×`** | **`16.65×`** |
| 原生 MLX `fp16`（`mx.compile` + FiLM 预折叠 `fast::GN`） | AB2 (`272`) | `27.99 s` | `1,750 ms` | `0.98 TFLOP/s` | `2.64×` | `12.34×` |
| `16 核 ANE + MLX GPU` 异构并发（ETA 尾包门控 `12:4`） | AB2 (`272`) | `11.55 s` | `722 ms` | `2.37 TFLOP/s` | `6.40×` | `29.89×` |
| **纯 4D Core ML 16 核 ANE（`CPU_AND_NE`，零 5D 算子）** | **AB2 (`272`)** | **`10.94 s`** | **`683 ms`** | **`2.51 TFLOP/s`** | **`6.76×`** | **`31.58×`** |

### 五阶 Roofline 加速与自动带宽门控

1. **先立 Fail-Closed 数值门禁（`verify_numerical_parity`）**：锁定确定性 CPU `float32` 基准，同时校验全局/逐通道 RMSE、最大绝对误差与物理边界不变量。
2. **静态 + 动态双层清除 PyTorch MPS 陷阱（`audit_pytorch_mps_traps` & `guard_mps_runtime`）**：无条件覆盖全版本核心陷阱——切片卷积权重步幅错位（`MPS001`）、`GroupNorm + channels_last` 隐藏拷贝（`MPS002`）、小/中模型 `bfloat16 autocast` 转型乒乓（`MPS003`）、前向/循环内 `.item()`/`.cpu()` 同步气泡（`MPS004`）、SLC 工作集分块与 `float64`（`MPS005`）；同时对 `PyTorch >= 2.16` 自动门控已修复或已迁移原生 Metal 的算子（`MPS006`–`MPS010`）。
3. **原生 MLX 编译融合（`benchmark_roofline`）**：零拷贝 `NCHW -> NHWC` 权重转换 + `fast::group_norm` + `mx.compile` 整步静态图融合。
4. **单 Pass 自定义 Metal 着色器（`bench_custom_metal_kernel`）**：对齐 `32` 通道 `simdgroup_matrix` 边界，单次访存融合多算子瓶颈并自动校验数值等价。
5. **分代与带宽门控异构调度（`profile_ane_placement` & `probe_silicon_roofline`）**：
   - **M1–M4 基础共享带宽档（小于 `200 GB/s`）**：当激活工作集超出 `0.5 × SLC` 时自动输出 `pure_ane_cpu_and_ne`（独占纯 4D 16 核 ANE，规避双擎并发引起的 `+41%` DRAM 总线争用）；当工作集驻留于 SLC 内时自动输出 `eta_gated_ane_plus_gpu`。
   - **M1–M4 Pro / Max / Ultra 高带宽档（`200–1092 GB/s`）**：自动启用带实时 ETA 尾包门控的 `16 核 ANE + MLX GPU` 双擎并发。
   - **M5 / M5 Pro（`Apple10`）**：优先路由至 GPU 每核内置 **Neural Accelerators**（`m5_gpu_neural_accelerators`）执行原位张量融合；在 `macOS 27+` 下支持 **Metal 4.1 原生硬件 FP8** 张量加速。

### PyTorch 2.16、Metal 4.1 原生 FP8 与 MLX 0.33.0 版本兼容说明

- **PyTorch `2.16+` 版本门控（`_parse_torch_version >= (2, 16)`）**：
  - **原生 Metal 内核迁移（`native_metal_in_torch="2.16"`，`MPS006`）**：Attention（M5 Pro `~2.44×` / M3 Ultra `~2.07×`）、FFT（`r2c ~2.27×`、`c2c ~1.64×`）、`layer_norm` 反向（`~3.45×`）与 `LSTM` 已迁入原生 Metal，在 `2.16+` 不再无条件提示迁离 MPS 或回退 CPU。
  - **缺陷与性能回归修复（`fixed_in_torch="2.16"`，`MPS007`–`MPS010`）**：U-Net 上采样前向布局回归（较 `2.13` 慢 `~5.6×`）已修复；`stride=1` `max_pool2d` 现已正确传播 `NaN`（静默吞 `NaN` 风险提示仅对 `< 2.16` 触发）；`torch.use_deterministic_algorithms(True)` 已覆盖 MPS `scatter_reduce`、`index_reduce` 及 `grid_sample` / `interpolate` / 池化反向；超 `2^31 - 1` 元素大张量 64-bit 归约索引（`norm` / `std` / `var`、`linalg.cross`）已恢复。
  - **移除 `torch.jit.*` 前端**：PyTorch `2.16` 已移除 `torch.jit.script` / `torch.jit.trace` 前端；请统一使用 `torch.export`（Core ML / AOT 静态图导出）与 `torch.compile`（JIT 编译加速），仓库同时完整保留对 `PyTorch 2.7.x` 的向下兼容。
  - **全版本无条件保留的核心守卫**：`MPS001`（非连续切片权重步幅错位与 `auto_fix_contiguous=True` `.contiguous()` 热修复）、`MPS002`（`GroupNorm + channels_last` 布局抖动）、`MPS003`（`bfloat16 autocast` 小/中模型开销）、`MPS004`（宿主-设备同步停顿）、SLC 工作集分块与 `MPS005`（无原生 `float64`）。
- **MLX `0.33.0`（2026-12-17 发布）**：
  - 设置环境变量 `MLX_ENABLE_INT8_QMM=1` 可启用 INT8 量化矩阵乘（`quantized_matmul`）加速路径。
  - `mlx >= 0.33.0` 官方预编译轮子要求 **`macOS 15+` 且 `Python 3.11+`**（`Python 3.10` 或 `macOS 14` 环境自动锁定 `mlx <= 0.32.5`）。
  - 切片分隔高级索引变更（MLX Issue `#5203`）：`mx.array.__setitem__` 在含 `:` 切片分隔的高级索引赋值（如 `arr[idx_a, :, idx_b] = rhs`）中已改为 **advanced-dim-first** 右侧形状约定（对齐 NumPy），旧轴序右侧张量将触发 `ValueError: [broadcast_shapes]`。

## Citation / 引用

This repository provides a standard `CITATION.cff` (`v1.2.0`) supported natively by GitHub and Zenodo:

```bibtex
@software{guo2026applesiliconaccel,
  author       = {Guo, Qi},
  title        = {{apple-silicon-accel: Agent Skill and User-Space FastMCP Server for Roofline Acceleration and Fail-Closed Numerical Parity on Apple Silicon}},
  year         = {2026},
  version      = {0.1.0},
  license      = {MIT}
}
```

## License

MIT License © 2026 Guo Qi.
