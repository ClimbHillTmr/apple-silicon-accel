# PyTorch MPS Traps and Deterministic Fixes

## 1. Non-Contiguous Sliced Weights in `F.conv2d` and `F.linear`

- **Symptom**: CPU `fp32` passes, MPS `fp32` produces `O(1)` wrong outputs (`RMSE > 1.0`) with zero warnings or exceptions.
- **Root Cause**: Slicing a parameter tensor along input channels (for example `w_sub = conv.weight[:, 1:, :, :]`) creates a view whose outer stride equals the unsliced stride (`(in_ch * kh * kw, kh * kw, kw, 1)`). Certain PyTorch MPS `Conv2d` kernels assume dense `out_ch` stride packing and read shifted weights.
- **Fix**: Call `.contiguous()` on any sliced weight view passed to `F.conv2d` or `F.linear`, or split distinct architectural branches into separate `nn.Conv2d` modules at initialization time.

```python
# Unsafe on MPS: non-contiguous outer channel stride
out = F.conv2d(x, self.stem.weight[:, 1:], self.stem.bias, padding=1)

# Safe on MPS: dense stride layout
out = F.conv2d(x, self.stem.weight[:, 1:].contiguous(), self.stem.bias, padding=1)
```

## 2. `GroupNorm` + `memory_format=torch.channels_last` Regression

- **Symptom**: Converting a `GroupNorm`-heavy UNet to `channels_last` slows MPS inference by 25%-45%.
- **Root Cause**: MPS `GroupNorm` dispatches contiguous `NCHW` reductions, triggering hidden `NCHW <-> NHWC` copies around every normalization block.
- **Fix**: Keep `GroupNorm` architectures in contiguous `NCHW` on PyTorch MPS. If `NHWC` locality is needed, port the forward pass to MLX where `NHWC` and `fast::group_norm` are both native.

## 3. Eager `torch.autocast("mps", dtype=torch.bfloat16)` Overhead

- **Symptom**: Enabling `autocast(device_type="mps", dtype=torch.bfloat16)` runs slower than `fp32` on models under 50M parameters.
- **Root Cause**: Eager `autocast` promotes normalization, reductions, and losses back to `fp32`, inserting dozens of `cast` kernels per step.
- **Fix**: Benchmark pure `fp32` against explicit `fp16` model weights (keeping ODE/integrator state accumulation in `fp32`). Keep whichever wins on `benchmark_roofline` while passing `verify_numerical_parity`.

## 4. SLC Cache Working-Set Sizing

- **Rule of Thumb**:
  - Base M-series (M1/M2/M3/M4): ~8-16 MiB SLC
  - Pro / Max: ~24-48 MiB SLC
  - Ultra: ~64-96 MiB SLC
- Keep peak per-step activation working set inside roughly 50%-70% of SLC (`draw_batch = 2` at `512x512`, `draw_batch = 4` at `256x256` on base M4) so tile reads hit on-die cache instead of saturating 120 GB/s LPDDR5X bandwidth.
