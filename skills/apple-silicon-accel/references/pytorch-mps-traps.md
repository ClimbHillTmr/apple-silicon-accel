# PyTorch MPS Traps and Deterministic Fixes

## 1. Unconditional Core Guards (Active Across All PyTorch Versions, Including `2.16+`)

The following four categories remain unpatched in upstream PyTorch `2.16` and are **unconditionally enforced** by `audit_pytorch_mps_traps` and `guard_mps_runtime` across `PyTorch 2.7.x` through `2.16+`:

### 1.1 Non-Contiguous Sliced Weights in `F.conv2d` and `F.linear` (`MPS001`)

- **Symptom**: CPU `fp32` passes, MPS `fp32` produces `O(1)` wrong outputs (`RMSE > 1.0`) with zero warnings or exceptions.
- **Root Cause**: Slicing a parameter tensor along input channels (for example `w_sub = conv.weight[:, 1:, :, :]`) creates a view whose outer stride equals the unsliced stride (`(in_ch * kh * kw, kh * kw, kw, 1)`). Certain PyTorch MPS `Conv2d` / `Linear` kernels assume dense `out_ch` stride packing and read phase-shifted weights.
- **Fix**: Call `.contiguous()` on any sliced weight view passed to `F.conv2d` or `F.linear`, or split distinct architectural branches into separate `nn.Conv2d` modules at initialization time.
- **One-Line Runtime Guard (for Multi-File & Third-Party Libraries)**: Wrap any `nn.Module` (`diffusers`, `timm`, custom research repos) in `guard_mps_runtime(model)` to intercept cross-file sliced weights, `GroupNorm + channels_last` (`MPS002`), implicit `.item()` / `.cpu()` / `bool(t)` syncs (`MPS004`), and `float64` casts (`MPS005`) during live `forward()` execution—or pass `auto_fix_contiguous=True` to hot-heal third-party `MPS001` weight views automatically:

```python
from apple_silicon_accel_mcp import guard_mps_runtime

# Fail-closed guard (raises MpsRuntimeTrapError immediately on MPS001)
with guard_mps_runtime(model) as guard:
    out = model(x)

# Or hot-heal uneditable third-party libraries on the fly
with guard_mps_runtime(model, auto_fix_contiguous=True) as guard:
    out = model(x)
```

### 1.2 `GroupNorm` + `memory_format=torch.channels_last` Regression (`MPS002`)

- **Symptom**: Converting a `GroupNorm`-heavy UNet to `channels_last` slows MPS inference by 25%-45%.
- **Root Cause**: MPS `GroupNorm` dispatches contiguous `NCHW` reductions, triggering hidden `NCHW <-> NHWC` copies around every normalization block.
- **Fix**: Keep `GroupNorm` architectures in contiguous `NCHW` on PyTorch MPS. If `NHWC` locality is needed, port the forward pass to MLX where `NHWC` and `fast::group_norm` are both native.

### 1.3 Eager `torch.autocast("mps", dtype=torch.bfloat16)` Overhead (`MPS003`)

- **Symptom**: Enabling `autocast(device_type="mps", dtype=torch.bfloat16)` runs slower than `fp32` on small and medium models (under ~50M parameters).
- **Root Cause**: Eager `autocast` promotes normalization, reductions, and losses back to `fp32`, inserting dozens of `cast` kernels per step.
- **Fix**: Benchmark pure `fp32` against explicit `fp16` model weights (keeping ODE/integrator state accumulation in `fp32`). Keep whichever wins on `benchmark_roofline` while passing `verify_numerical_parity`.

### 1.4 Host-Device Sync Stalls (`MPS004`), No Native `float64` (`MPS005`), and SLC Working-Set Sizing

- **Host-Device Sync Stalls (`MPS004`)**: Avoid `.item()`, `.cpu()`, `.numpy()`, `bool(tensor)`, and `nonzero` inside inner forward/training loops; replace scalar branch conditions with `torch.where` and defer host transfers to outer logging boundaries.
- **No Native `float64` (`MPS005`)**: Neither Metal GPUs (MPS/MLX) nor Core ML ANE natively accelerate `float64`; cast boundary arrays to `float32` before device transfer.
- **SLC Cache Working-Set Sizing**:
  - Base M-series (M1/M2/M3/M4/M5): ~8-16 MiB SLC
  - Pro / Max: ~24-48 MiB SLC
  - Ultra: ~64-96 MiB SLC
  - Keep peak per-step activation working set inside roughly 50%-70% of SLC (`draw_batch = 2` at `512x512`, `draw_batch = 4` at `256x256` on base M4) so tile reads hit on-die cache instead of saturating LPDDR5X bandwidth.

## 2. PyTorch 2.16 (`>= 2.16`) Version-Gated Fixes & Native Metal Migrations

Both `audit_pytorch_mps_traps` and `guard_mps_runtime` parse `torch.__version__` via `_parse_torch_version` (supporting `dev` / `rc` / `+local` suffixes) and gate the following items at `(major, minor) >= (2, 16)` so `2.16+` environments no longer emit stale off-MPS or CPU-fallback warnings:

| Rule ID | Gating Tag | `< 2.16` Hazard / Bottleneck | `>= 2.16` Status |
| :--- | :---: | :--- | :--- |
| `MPS006` | `native_metal_in_torch="2.16"` | Legacy MPSGraph / fallback overhead on Attention, FFT, `layer_norm` backward, and `LSTM`. | **Migrated to native Metal kernels**: Attention (`~2.44x` M5 Pro / `~2.07x` M3 Ultra), FFT (`r2c ~2.27x`, `c2c ~1.64x`), `layer_norm` backward (`~3.45x`), and `LSTM`. |
| `MPS007` | `fixed_in_torch="2.16"` | U-Net spatial upsampling (`F.interpolate` / `nn.Upsample`) suffered a `~5.6x` forward layout regression vs `2.13`. | **Fixed**: U-Net upsample forward layout regression resolved. |
| `MPS008` | `fixed_in_torch="2.16"` | Stride-1 `max_pool2d` on MPS could silently swallow `NaN` activations instead of propagating `NaN`. | **Fixed**: `max_pool2d(..., stride=1)` properly propagates `NaN` on MPS (risk alert gated strictly to `< 2.16`). |
| `MPS009` | `fixed_in_torch="2.16"` | `torch.use_deterministic_algorithms(True)` lacked MPS implementations for key scatter/index/backward ops. | **Fixed**: Deterministic MPS coverage added for `scatter_reduce`, `index_reduce`, and `grid_sample` / `interpolate` / pooling backward. |
| `MPS010` | `fixed_in_torch="2.16"` | Large tensors (`> 2^31 - 1` elements) risked 32-bit reduction index truncation on MPS. | **Fixed**: 64-bit reduction indexing restored across `norm` / `std` / `var` and `linalg.cross`. |

### TorchScript (`torch.jit.*`) Removal in PyTorch 2.16

PyTorch `2.16` removed the legacy `torch.jit.script` / `torch.jit.trace` frontends. Replace any remaining TorchScript export or JIT wrappers with `torch.export.export(...).run_decompositions({})` (for Core ML / ahead-of-time graph export) or `torch.compile` (for JIT execution).
