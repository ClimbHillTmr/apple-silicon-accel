# MLX `mx.compile`, `fast::*`, and Custom Metal Kernel Patterns

## 1. Zero-Copy PyTorch-to-MLX Weight Mapping

PyTorch `Conv2d` stores weights as `[O, I, kH, kW]` (`NCHW`), whereas `mlx.core.conv2d` expects `[O, kH, kW, I]` (`NHWC`). Convert once when building the MLX runner:

```python
import mlx.core as mx
import numpy as np

def torch_conv_to_mlx(weight_t, dtype=mx.float16):
    arr = weight_t.detach().cpu().to(dtype=torch.float32).numpy()
    arr_nhwc = np.ascontiguousarray(np.transpose(arr, (0, 2, 3, 1)))
    return mx.array(arr_nhwc).astype(dtype)
```

## 2. Stateless `mx.compile` Step Fusion

`mx.compile` traces pure array functions and fuses chains of elementwise ops (`SiLU`, `FiLM` modulation, skip additions, ODE Euler/Heun updates) into single Metal dispatches:

1. Pre-convert model parameters into a nested dict/tuple of `mx.array`.
2. Use `mlx.nn.GroupNorm(groups, dims, eps=1e-5, pytorch_compatible=True)` or `mx.fast.rms_norm` / `mx.fast.layer_norm` / `mx.fast.scaled_dot_product_attention` so MLX emits C++ `fast::*` primitives inside the compiled graph.
3. Call `mx.eval(y)` once per outer trajectory or batch chunk, never after every layer.

## 3. Fused Single-Pass Metal Kernel (`mx.fast.metal_kernel`)

When `GroupNorm + FiLM + SiLU` dominates memory bandwidth, fuse them with `mx.fast.metal_kernel` so feature maps stay in threadgroup/register memory:

```python
import mlx.core as mx

_FUSED_SCALE_SHIFT_SILU = mx.fast.metal_kernel(
    name="fused_film_silu",
    input_names=["x", "gamma", "beta", "channels"],
    output_names=["out"],
    source="""
        uint elem = thread_position_in_grid.x;
        uint c = elem % channels;
        T g = gamma[(thread_position_in_grid.y * channels) + c];
        T b = beta[(thread_position_in_grid.y * channels) + c];
        T val = x[elem] * (T(1.0f) + g) + b;
        T sig = T(1.0f) / (T(1.0f) + metal::exp(-float(val)));
        out[elem] = val * sig;
    """,
)
```

Always validate any custom kernel with `bench_custom_metal_kernel` against a pure reference implementation at `fp32` and `fp16` before shipping.

## 4. MLX `0.33.0` (`2026-12-17`) Compatibility & Quantized Matmul Notes

- **INT8 Quantized Matmul (`MLX_ENABLE_INT8_QMM=1`)**: Export `MLX_ENABLE_INT8_QMM=1` in user-space environments to activate accelerated INT8 quantized matrix multiplication paths in MLX `0.33.0+`.
- **Prebuilt Wheel Requirements**: Official PyPI binary wheels for `mlx >= 0.33.0` require **`macOS 15+` and `Python 3.11+`**. Environments running `Python 3.10` or `macOS 14` must pin `mlx <= 0.32.5` (or build from source).
- **Slice-Separated Advanced Indexing (`mx.array.__setitem__`, Issue `#5203`)**: When advanced array/integer indices are separated by `:` slices (e.g., `buf[idx_batch, :, idx_token] = rhs`), MLX `0.33.0+` places the advanced-indexed dimensions **first** in the required RHS shape (matching NumPy's advanced-dim-first rule) rather than keeping slice axes in-place. Transpose `rhs` to advanced-dim-first order (or prefer functional scatter/concat updates inside `mx.compile`) to avoid `ValueError: [broadcast_shapes]`.
