# PyTorch MPS Traps and Deterministic Fixes

## 1. Non-Contiguous Sliced Weights in `F.conv2d` and `F.linear` (`MPS001`)

- **Symptom**: CPU `fp32` passes, MPS `fp32` produces `O(1)` wrong outputs (`RMSE > 1.0`) with zero warnings or exceptions.
- **Root Cause**: Slicing a parameter tensor along input channels (for example `w_sub = conv.weight[:, 1:, :, :]`) creates a view whose outer stride equals the unsliced stride (`(in_ch * kh * kw, kh * kw, kw, 1)`). Certain PyTorch MPS `Conv2d` kernels assume dense `out_ch` stride packing and read shifted weights.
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

## 2. `GroupNorm` + `memory_format=torch.channels_last` Regression (`MPS002`)

- **Symptom**: Converting a `GroupNorm`-heavy UNet to `channels_last` slows MPS inference by 25%-45%.
- **Root Cause**: MPS `GroupNorm` dispatches contiguous `NCHW` reductions, triggering hidden `NCHW <-> NHWC` copies around every normalization block.
- **Fix**: Keep `GroupNorm` architectures in contiguous `NCHW` on PyTorch MPS. If `NHWC` locality is needed, port the forward pass to MLX where `NHWC` and `fast::group_norm` are both native.

## 3. Eager `torch.autocast("mps", dtype=torch.bfloat16)` Overhead (`MPS003`)

- **Symptom**: Enabling `autocast(device_type="mps", dtype=torch.bfloat16)` runs slower than `fp32` on models under 50M parameters.
- **Root Cause**: Eager `autocast` promotes normalization, reductions, and losses back to `fp32`, inserting dozens of `cast` kernels per step.
- **Fix**: Benchmark pure `fp32` against explicit `fp16` model weights (keeping ODE/integrator state accumulation in `fp32`). Keep whichever wins on `benchmark_roofline` while passing `verify_numerical_parity`.

## 4. SLC Cache Working-Set Sizing

- **Rule of Thumb**:
  - Base M-series (M1/M2/M3/M4): ~8-16 MiB SLC
  - Pro / Max: ~24-48 MiB SLC
  - Ultra: ~64-96 MiB SLC
- Keep peak per-step activation working set inside roughly 50%-70% of SLC (`draw_batch = 2` at `512x512`, `draw_batch = 4` at `256x256` on base M4) so tile reads hit on-die cache instead of saturating 120 GB/s LPDDR5X bandwidth.
