# apple-silicon-accel

**Skill + User-Space FastMCP Server for CUDA-Class Acceleration & Fail-Closed Numerical Parity on Apple Silicon (M1–M5)**

[English](#english) | [简体中文](#简体中文)

---

<a id="english"></a>

## Why `apple-silicon-accel`?

Porting PyTorch, scientific computing, vision, or diffusion/flow-matching workloads to Apple Silicon often stalls around **10%–15% of the chip's physical Roofline**—or worse, introduces silent `O(1)` numerical corruption. Neither a standalone Agent Skill nor a standalone MCP server solves the full problem:

- **Skill Only ("Brain without Hands")**: Static `SKILL.md` guidance teaches an agent *how* to rewrite bottlenecks, but coding agents running inside macOS Seatbelt sandboxes (`sandbox-exec`) cannot access `IOAccelerator`. Inside the sandbox, `torch.backends.mps.is_available()` returns `False`, `mlx.core` cannot initialize a Metal device, and thermal throttling goes unseen.
- **MCP Only ("Hands without Brain")**: Raw profiling tools expose hardware metrics, yet agents still apply CUDA habits that backfire on Apple Silicon—forcing `torch.channels_last` onto `GroupNorm` UNets (triggering dozens of hidden NCHW↔NHWC copies), passing sliced weights `weight[:, 1:]` directly into `F.conv2d` on MPS (causing silent phase-shifted channel corruption), or leaving the **16-core Apple Neural Engine (ANE)** completely idle at `0%`.
- **Dual-Engine Closed Loop (`SKILL.md` + User-Space `FastMCP`)**: `SKILL.md` injects a 5-stage Roofline optimization playbook into any coding agent, while the user-space `apple-silicon-accel-mcp` daemon executes real Metal GPU, MLX `mx.compile`, custom MSL shaders, and Core ML ANE diagnostics outside sandbox GPU restrictions under a **fail-closed numerical parity gate**.

## Architecture

```text
apple-silicon-accel/
├── .github/workflows/ci.yml               # Linux + Apple Silicon (macOS arm64) CI matrix
├── CITATION.cff                           # CFF 1.2.0 academic & Zenodo citation metadata
├── pyproject.toml                         # Package & CLI: `apple-silicon-accel-mcp`
├── skills/
│   └── apple-silicon-accel/
│       ├── SKILL.md                       # 5-stage Apple Silicon Roofline workflow (<500 lines)
│       └── references/
│           ├── pytorch-mps-traps.md       # Sliced-weight stride bug, GroupNorm layout thrashing, SLC sizing
│           ├── mlx-compile-and-metal.md   # Zero-copy NCHW->NHWC, mx.compile, mx.fast.metal_kernel templates
│           ├── coreml-ane-dispatch.md     # 4D BC1S + 1x1 Conv2d rewrites & unified-memory bandwidth gating
│           └── m4-vs-m5-roofline.md       # M1-M4 (Apple7-Apple9) vs. M5 (Apple10 Neural Accelerators)
├── src/
│   └── apple_silicon_accel_mcp/
│       ├── server.py                      # FastMCP server (stdio / streamable-http / --dump-probe)
│       ├── hardware.py                    # sysctl + ioreg AGX + libobjc NSProcessInfo thermal probe
│       ├── ast_auditor.py                 # Static AST + tensor stride geometry detector (MPS001..ANE001)
│       ├── parity_gate.py                 # Fail-closed CPU fp32 parity gate & channel divergence locator
│       ├── roofline_bench.py              # Isolated warm-up subprocess Roofline profiler
│       ├── ane_inspector.py               # Static ANE readiness + live coremltools MIL / MLComputePlan audit
│       └── metal_kernel_bench.py          # Isolated mx.fast.metal_kernel JIT parity + bandwidth runner
└── tests/
    ├── test_mps_stride_trap_regression.py # Regression suite for the MPS sliced-weight outer-stride trap
    ├── test_mcp_tools_mvp.py              # Unit & integration tests across all 6 FastMCP tools
    └── test_release_contracts.py          # SKILL.md, CITATION.cff, and version-sync release gates
```

## The 6 Core FastMCP Tools

| Tool Name | Purpose | Fail-Closed Guarantee |
| :--- | :--- | :--- |
| `probe_silicon_roofline` | Detects M1–M5 chip tier, P/E/GPU/ANE cores, unified memory bandwidth, SLC cache budget, `NSProcessInfo.thermalState`, and Seatbelt `IOAccelerator` blocks. | Never guesses GPU availability; probes `mlx` in an isolated child process to survive Seatbelt `SIGABRT`. |
| `audit_pytorch_mps_traps` | Scans Python files or directories for `MPS001` (non-contiguous sliced weights), `MPS002` (`GroupNorm` + `channels_last`), `MPS003` (`mps` `bf16` autocast), `MPS004` (loop `.item()` sync), `MPS005` (`float64`), `SIMD001` (32-ch alignment), and `ANE001`. | Flags `MPS001` as `CRITICAL` (`status: "FAIL"`) across both inline slices and variable-aliased views. |
| `verify_numerical_parity` | Compares candidate outputs (`.npy`/`.npz` or live script entrypoints / PyTorch MPS backends) against deterministic CPU `float32`. | Immediately returns `FAIL` on `NaN`/`Inf`, shape mismatch, or tolerance breach; returns `BLOCKED` (never fake `PASS`) if hardware is unavailable. |
| `benchmark_roofline` | Runs isolated warmed-up subprocesses across CPU, PyTorch MPS (`fp32`/`fp16`), and MLX (`mx.compile` `fp16`/`bf16`), computing TFLOP/s, GB/s, ridge-point regime, and thermal state. | Synchronizes Metal command queues (`torch.mps.synchronize()`, `mx.eval`) on every timed iteration. |
| `profile_ane_placement` | Performs static ANE constraint checks (`BC1S` 4D shape, `1x1 Conv2d`, dynamic ops) and exports via `coremltools` to inspect MIL op histograms & `MLComputePlan` residency (`ANE` vs `GPU` vs `CPU`). | Reports `BLOCKED` + deterministic static blockers when `coremltools` is absent rather than fabricating ANE ratios. |
| `bench_custom_metal_kernel` | Compiles an `mx.fast.metal_kernel` MSL shader in a child worker, verifies parity against `def reference(*inputs)`, and measures effective bandwidth & speedup. | Refuses to report any speedup if `RMSE` or `max_abs_err` exceeds parity tolerance. |

## Highlighted Catch: PyTorch MPS Sliced-Weight Stride Trap (`MPS001`)

When slicing a `Conv2d` parameter along input channels—for example, `w_dyn = self.stem.weight[:, 1:, :, :]` on a `(24, 5, 3, 3)` stem—the resulting view has shape `(24, 4, 3, 3)` but retains an **outer channel stride of `45` instead of `36`**. Certain PyTorch MPS convolution paths pack `24 * 36` contiguous elements starting from `w_dyn.data_ptr()`:

- Output channel `o = 0` matches CPU `float32` to `0.0` error (fooling single-channel spot checks).
- Output channels `o = 1..23` read weights phase-shifted by `9 * o` elements, producing finite `O(1)` corrupted activations with zero warnings.
- **Fix**: Materialize `.contiguous()` (`self.stem.weight[:, 1:].contiguous()`) or split architectural stems at `__init__`. Both `audit_pytorch_mps_traps` and `tests/test_mps_stride_trap_regression.py` guard this invariant automatically.

## Verified M4 Hardware Benchmark (`512×512` Scientific Flow-Matching U-Net)

Measured end-to-end on a fanless **Apple M4 MacBook Air (`Mac16,12`, 10-core GPU, 16-core ANE, `120 GB/s` unified memory, `12 MiB` SLC)** reconstructing real `512×512` Bruker AFM topography (`16` ensemble draws, `16` ODE steps, zero retraining, strict `0.0 nm` hard-anchor parity):

| Backend & Optimization Stage | ODE Solver (`NFE`) | Total Wall Time | Per-Draw Latency | Effective Throughput | Speedup vs. MPS `fp32` | Speedup vs. CPU `fp32` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch CPU `fp32` (scaled from `32 NFE`) | Heun (`512`) | `~345.35 s` | `21,584 ms` | `0.15 TFLOP/s` | `0.21×` | `1.00×` |
| Baseline PyTorch MPS `fp32` | Heun (`512`) | `73.95 s` | `4,622 ms` | `0.70 TFLOP/s` | `1.00×` | `4.67×` |
| Zero-Sync PyTorch MPS `fp16` (`MPS004` fixed, `B=2`) | Heun (`512`) | `63.85 s` | `3,991 ms` | `0.81 TFLOP/s` | `1.16×` | `5.41×` |
| Native MLX `fp16` (`mx.compile` + folded-FiLM `fast::GN`) | Heun (`512`) | `55.36 s` | `3,460 ms` | `0.93 TFLOP/s` | `1.34×` | `6.24×` |
| Hetero `16-Core ANE + MLX GPU` (`fp16`, dynamic steal) | Heun (`512`) | `26.36 s` | `1,648 ms` | `1.96 TFLOP/s` | `2.81×` | `13.10×` |
| **Pure-4D Core ML 16-Core ANE (`CPU_AND_NE`, `0` 5D ops)** | **Heun (`512`)** | **`20.74 s`** | **`1,296 ms`** | **`2.49 TFLOP/s`** | **`3.57×`** | **`16.65×`** |
| Native MLX `fp16` (`mx.compile` + folded-FiLM `fast::GN`) | AB2 (`272`) | `27.99 s` | `1,750 ms` | `0.98 TFLOP/s` | `2.64×` | `12.34×` |
| Hetero `16-Core ANE + MLX GPU` (ETA Straggler Guard `12:4`) | AB2 (`272`) | `11.55 s` | `722 ms` | `2.37 TFLOP/s` | `6.40×` | `29.89×` |
| **Pure-4D Core ML 16-Core ANE (`CPU_AND_NE`, `0` 5D ops)** | **AB2 (`272`)** | **`10.94 s`** | **`683 ms`** | **`2.51 TFLOP/s`** | **`6.76×`** | **`31.58×`** |

> **Unified-Memory Bandwidth Contention Insight**: Why does **Pure-4D 16-Core ANE alone (`10.94 s`)** beat **`ANE + MLX GPU` co-execution (`11.55 s`)** even after ETA straggler gating (`ANE=12, GPU=4`)? On a `120 GB/s` base M4 where `512×512` feature maps (`~25 MiB`) exceed the `12 MiB` SLC, ANE solo executes `1,367 ms/packet`, whereas waking the Metal GPU concurrently thrashes SLC/DRAM and slows ANE to `1,925 ms/packet` (`+41%` contention penalty). `apple-silicon-accel` codifies this law directly into `SKILL.md`.

## Quickstart

### 1. Install the User-Space MCP Server

```bash
cd /Users/cht/GitHub/apple-silicon-accel

# Minimal core + test runner
uv venv && uv pip install -e ".[dev]"

# Full Apple Silicon acceleration stack (PyTorch MPS + MLX + Core ML ANE)
uv pip install -e ".[torch,mlx,coreml,dev]"

# Verify hardware probe directly from terminal
uv run apple-silicon-accel-mcp --dump-probe
```

### 2. Connect to Your Coding Agent (User-Space `stdio`)

Add to your MCP configuration (`claude_desktop_config.json`, `.mcp.json`, Cursor, Gemini CLI / Gemini for Mac, or Antigravity):

```json
{
  "mcpServers": {
    "apple-silicon-accel": {
      "command": "uv",
      "args": [
        "--directory",
        "/Users/cht/GitHub/apple-silicon-accel",
        "run",
        "apple-silicon-accel-mcp"
      ]
    }
  }
}
```

### 3. Install the Reusable Agent Skill

- **Gemini Skills**: Import `skills/apple-silicon-accel/` (already registered locally as `apple-silicon-accel`).
- **Claude Code / Codex / Open Skills CLI**:
  ```bash
  # Project-scoped or user-scoped symlink
  mkdir -p ~/.claude/skills
  ln -s /Users/cht/GitHub/apple-silicon-accel/skills/apple-silicon-accel ~/.claude/skills/apple-silicon-accel
  ```

### 4. Run Tests

```bash
# Via pytest
uv run pytest

# Or zero-dependency stdlib unittest
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

---

<a id="简体中文"></a>

## 为什么需要 `apple-silicon-accel`？（中文文档）

在 Apple Silicon（M1–M5）上运行照搬自 CUDA 生态的 PyTorch、科学计算、计算机视觉或扩散/流匹配模型时，实际有效吞吐往往连芯片物理 Roofline 的 **10%–15%** 都吃不到，甚至会触发无报错的 `O(1)` 静默数值算错。单靠 Skill 或单靠 MCP 都无法彻底闭环：

- **只用 `SKILL.md`（有脑无手）**：静态提示词能教会 Agent 改写范式，但运行在 macOS Seatbelt 沙箱（`sandbox-exec`）内的 Agent 被拦截了 `IOAccelerator` 硬件句柄——沙箱内 `mps_available` 恒为 `False`、`mlx` 无法初始化 Metal 设备，也感知不到无风扇 MacBook Air 的热节流降频。
- **只用 `MCP Server`（有手无脑）**：只暴露测速工具时，Agent 不知道何时必须给切片卷积权重补 `.contiguous()`（规避 MPS 外层通道步幅错位 Bug）、何时在 `GroupNorm` 网络上禁用 `channels_last`（消除每步数十次隐藏 NCHW↔NHWC 拷贝）、以及如何将骨干网络改写为纯四维 `BC1S` + `1×1 Conv2d` 唤醒闲置的 **16 核 Apple 神经引擎（ANE）**。
- **同仓双引擎闭环（`SKILL.md` + 用户态 `FastMCP`）**：`SKILL.md` 向任意 Agent 注入经实战验证的五阶 Roofline 加速方法论；运行在 macOS **用户态**的 `apple-silicon-accel-mcp` 拥有完整的 Metal GPU 与 Core ML ANE 权限，在**严格 Fail-Closed 数值等价门禁**保护下完成真机剖析、算子融合验证与异构落位审计。

## M4 真机实测加速基准（`512×512` 科学流匹配 U-Net，零重训）

在无风扇 **Apple M4 MacBook Air（`Mac16,12`，10 核 GPU + 16 核 ANE，`120 GB/s` 统一内存，`12 MiB` SLC）** 上对真实 `512×512` Bruker AFM 形貌进行 `16` 条样本 × `16` 步 ODE 采样重建（零重训，硬锚点残差严格 `0.0 nm`）：

| 后端与优化阶段 | 求解器 (`NFE`) | 总耗时 | 单样本耗时 | 有效算力 | 相比 MPS `fp32` 加速比 | 相比 CPU `fp32` 加速比 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch CPU `fp32`（由 `32 NFE` 等比折算） | Heun (`512`) | `~345.35 s` | `21,584 ms` | `0.15 TFLOP/s` | `0.21×` | `1.00×` |
| 原始 PyTorch MPS `fp32` 基线 | Heun (`512`) | `73.95 s` | `4,622 ms` | `0.70 TFLOP/s` | `1.00×` | `4.67×` |
| 零同步 PyTorch MPS `fp16`（清除 `MPS004`，`B=2`） | Heun (`512`) | `63.85 s` | `3,991 ms` | `0.81 TFLOP/s` | `1.16×` | `5.41×` |
| 原生 MLX `fp16`（`mx.compile` + FiLM 预折叠 `fast::GN`） | Heun (`512`) | `55.36 s` | `3,460 ms` | `0.93 TFLOP/s` | `1.34×` | `6.24×` |
| `16 核 ANE + MLX GPU` 异构并发（动态窃取） | Heun (`512`) | `26.36 s` | `1,648 ms` | `1.96 TFLOP/s` | `2.81×` | `13.10×` |
| **纯 4D Core ML 16 核 ANE（`CPU_AND_NE`，零 5D 算子）** | **Heun (`512`)** | **`20.74 s`** | **`1,296 ms`** | **`2.49 TFLOP/s`** | **`3.57×`** | **`16.65×`** |
| 原生 MLX `fp16`（`mx.compile` + FiLM 预折叠 `fast::GN`） | AB2 (`272`) | `27.99 s` | `1,750 ms` | `0.98 TFLOP/s` | `2.64×` | `12.34×` |
| `16 核 ANE + MLX GPU` 异构并发（ETA 尾包门控 `12:4`） | AB2 (`272`) | `11.55 s` | `722 ms` | `2.37 TFLOP/s` | `6.40×` | `29.89×` |
| **纯 4D Core ML 16 核 ANE（`CPU_AND_NE`，零 5D 算子）** | **AB2 (`272`)** | **`10.94 s`** | **`683 ms`** | **`2.51 TFLOP/s`** | **`6.76×`** | **`31.58×`** |

> **统一内存带宽争用定律（Unified-Memory Contention Law）**：即便在 ETA 尾包门控将 `AB2` 负载收敛到 `ANE=12, GPU=4`（从 `13.78 s` 降至 `11.55 s`）后，**独占 16 核纯 4D ANE（`10.94 s`）依然比 `ANE + GPU` 双擎并发更快**。原因在于 `512×512` 激活工作集（`~25 MiB`）超出了 M4 的 `12 MiB` 片上 SLC——独占 ANE 时单包（`B=2`）仅需 `1,367 ms`，而同时唤醒访存受限的 Metal GPU 会冲刷共享 SLC 并抢走约 `30%–40%` 的 `120 GB/s` 统一内存带宽，导致 ANE 单包拉长至 `1,925 ms`（`+41%` 争用损耗）。本库已将该带宽门控准则固化至 `SKILL.md` 第五步。

## 五阶加速路线图（M1–M4 vs. M5 分代路由）

1. **先立 Fail-Closed 数值门禁**：锁定 CPU `float32` 确定性基准（同时校验 RMSE、最大绝对误差与物理/几何锚点不变量），任何超阈值的优化一律自动判定 `FAIL`。
2. **清除 PyTorch MPS 四大陷阱**：静态+动态拦截切片权重非连续步幅（`MPS001`）、`GroupNorm + channels_last` 布局抖动（`MPS002`）、`bfloat16 autocast` 类型乒乓（`MPS003`）与循环内 `.item()` 同步阻塞（`MPS004`），并按芯片片上 SLC 容量反推最优微批次大小。
3. **带宽受限循环迁移至原生 MLX**：利用统一内存零拷贝完成 `NCHW -> NHWC` 权重映射，启用 `mlx.nn.GroupNorm(..., pytorch_compatible=True)` 触发底层 C++ `fast::group_norm` 融合核，并用 `mx.compile` 静态融合整步求解器。
4. **自定义单 Pass Metal 融合内核**：对 `GroupNorm + FiLM + SiLU` 等高频访存瓶颈，对齐 `32` 通道 `simdgroup_matrix` 边界，通过 `mx.fast.metal_kernel` 在片上寄存器/线程组内存中单次读写完成融合计算。
5. **分代与带宽门控调度（唤醒 16 核 ANE vs. M5 GPU 神经加速器）**：
   - **M1–M4 (`Apple7`–`Apple9`)**：通过 `coremltools` 将静态形状骨干重构为纯 4D FP16 `.mlpackage`；在基础版芯片（`120–153 GB/s`）且激活超出 `0.5 × SLC` 时直接采用 **独占 16 核纯 4D ANE (`CPU_AND_NE`)** 规避统一内存争用，在 SLC 驻留形状或 Pro/Max/Ultra 高带宽芯片（`>= 273 GB/s`）上启用 **ETA 门控 `16 核 ANE + Metal GPU`** 双擎并发。
   - **M5 (`Apple10`)**：优先利用每颗 GPU 核心内置 **Neural Accelerators** 的 Metal 4 / MLX 张量原语原位融合矩阵与卷积算子，免除跨引擎桥接开销。

## 快速上手与回归验证

```bash
cd /Users/cht/GitHub/apple-silicon-accel

# 1. 运行本机硬件 Roofline 与热节流探针
PYTHONPATH=src python3 -m apple_silicon_accel_mcp.server --dump-probe

# 2. 运行 MPS 步幅陷阱回归测试与 6 大 MCP 工具完整测试集
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Citation / 学术与工程引用

This repository ships a standard `CITATION.cff` (`v1.2.0`) recognized natively by GitHub's **"Cite this repository"** sidebar button and Zenodo DOI archiving:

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
