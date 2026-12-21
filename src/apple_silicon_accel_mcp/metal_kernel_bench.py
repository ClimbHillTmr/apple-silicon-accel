"""Isolated JIT verification & micro-benchmark runner for `mx.fast.metal_kernel` shaders."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any


def bench_custom_metal_kernel(
    kernel_name: str,
    msl_source: str,
    input_names: list[str],
    output_names: list[str],
    input_shapes: list[list[int]],
    output_shapes: list[list[int]],
    reference_code: str,
    grid: list[int] | None = None,
    threadgroup: list[int] | None = None,
    header: str = "",
    dtype: str = "float32",
    rmse_tol: float = 1e-3,
    max_abs_tol: float = 1e-2,
    warmup_iters: int = 3,
    bench_iters: int = 20,
    timeout_sec: float = 45.0,
) -> dict[str, Any]:
    """Compile, parity-verify (fail-closed), and benchmark a custom `mx.fast.metal_kernel`.

    Executes inside a dedicated child process so MSL syntax errors or Seatbelt IOAccelerator
    restrictions never crash the long-lived FastMCP server.

    `reference_code` must define `def reference(*inputs): ...` accepting MLX arrays (or NumPy
    arrays) and returning the expected output tensor (or list/tuple of output tensors).
    """
    if not kernel_name or not kernel_name.isidentifier():
        raise ValueError(f"kernel_name must be a valid C/MSL identifier, got {kernel_name!r}")
    if len(input_names) != len(input_shapes):
        raise ValueError("input_names and input_shapes must have matching lengths.")
    if len(output_names) != len(output_shapes):
        raise ValueError("output_names and output_shapes must have matching lengths.")
    if "def reference" not in reference_code:
        raise ValueError("reference_code must define `def reference(*inputs): ...`.")

    total_out_elems = 1
    for dim in output_shapes[0]:
        total_out_elems *= int(dim)
    resolved_grid = grid or [total_out_elems, 1, 1]
    resolved_tg = threadgroup or [min(256, max(1, total_out_elems)), 1, 1]

    worker = """
import json, statistics, sys, time
import numpy as np

cfg = json.loads(sys.argv[1])
try:
    import mlx.core as mx
except Exception as exc:
    print(json.dumps({
        "status": "BLOCKED",
        "passed": False,
        "fail_closed": True,
        "reason": f"MLX unavailable in current environment: {exc}"
    }))
    sys.exit(0)

if hasattr(mx, "metal") and not mx.metal.is_available():
    print(json.dumps({
        "status": "BLOCKED",
        "passed": False,
        "fail_closed": True,
        "reason": "mx.metal.is_available() is False (IOAccelerator blocked or non-Metal host)."
    }))
    sys.exit(0)

dtype_map = {
    "float32": (mx.float32, np.float32, 4.0),
    "fp32": (mx.float32, np.float32, 4.0),
    "float16": (mx.float16, np.float16, 2.0),
    "fp16": (mx.float16, np.float16, 2.0),
    "bfloat16": (mx.bfloat16, np.float32, 2.0),
    "bf16": (mx.bfloat16, np.float32, 2.0),
}
if cfg["dtype"].lower() not in dtype_map:
    print(json.dumps({"status": "FAIL", "passed": False, "fail_closed": True, "reason": f"Unsupported dtype: {cfg['dtype']}"}))
    sys.exit(0)

mx_dtype, _, bpe = dtype_map[cfg["dtype"].lower()]

ns = {"mx": mx, "np": np}
exec(cfg["reference_code"], ns)
ref_fn = ns["reference"]

mx.random.seed(42)
inputs = [mx.random.normal(tuple(s)).astype(mx_dtype) for s in cfg["input_shapes"]]
mx.eval(*inputs)

kernel = mx.fast.metal_kernel(
    name=cfg["kernel_name"],
    input_names=cfg["input_names"],
    output_names=cfg["output_names"],
    header=cfg["header"],
    source=cfg["msl_source"],
)

out_shapes = [tuple(s) for s in cfg["output_shapes"]]
out_dtypes = [mx_dtype for _ in out_shapes]
grid = tuple(cfg["grid"])
tg = tuple(cfg["threadgroup"])

def run_custom():
    outs = kernel(
        inputs=inputs,
        template=[("T", mx_dtype)],
        grid=grid,
        threadgroup=tg,
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    mx.eval(*outs)
    return outs

ref_raw = ref_fn(*inputs)
ref_list = list(ref_raw) if isinstance(ref_raw, (list, tuple)) else [ref_raw]
for r in ref_list:
    if hasattr(r, "dtype") and type(r).__module__.startswith("mlx"):
        mx.eval(r)

cand_list = run_custom()

ref_np = np.asarray(ref_list[0].astype(mx.float32)) if type(ref_list[0]).__module__.startswith("mlx") else np.asarray(ref_list[0], dtype=np.float32)
cand_np = np.asarray(cand_list[0].astype(mx.float32))

if ref_np.shape != cand_np.shape or not np.all(np.isfinite(cand_np)):
    print(json.dumps({
        "status": "FAIL",
        "passed": False,
        "fail_closed": True,
        "reason": f"Custom Metal kernel output invalid (shape {cand_np.shape} vs {ref_np.shape}, finite={bool(np.all(np.isfinite(cand_np)))})"
    }))
    sys.exit(0)

diff = np.abs(cand_np.astype(np.float64) - ref_np.astype(np.float64))
rmse = float(np.sqrt(np.mean(diff ** 2)))
max_abs = float(np.max(diff)) if diff.size > 0 else 0.0

if rmse > cfg["rmse_tol"] or max_abs > cfg["max_abs_tol"]:
    print(json.dumps({
        "status": "FAIL",
        "passed": False,
        "fail_closed": True,
        "parity_metrics": {"rmse": rmse, "max_abs_err": max_abs},
        "reason": f"Custom Metal kernel failed numerical parity gate (rmse={rmse:.6g}, max_abs={max_abs:.6g}). Refusing to report speedup."
    }))
    sys.exit(0)

for _ in range(cfg["warmup_iters"]):
    run_custom()
    r_out = ref_fn(*inputs)
    if type(r_out).__module__.startswith("mlx"):
        mx.eval(r_out)

custom_ms = []
for _ in range(cfg["bench_iters"]):
    t0 = time.perf_counter()
    run_custom()
    custom_ms.append((time.perf_counter() - t0) * 1000.0)

ref_ms = []
for _ in range(cfg["bench_iters"]):
    t0 = time.perf_counter()
    r_out = ref_fn(*inputs)
    if isinstance(r_out, (list, tuple)):
        mx.eval(*[x for x in r_out if type(x).__module__.startswith("mlx")])
    elif type(r_out).__module__.startswith("mlx"):
        mx.eval(r_out)
    ref_ms.append((time.perf_counter() - t0) * 1000.0)

med_custom = float(statistics.median(custom_ms))
med_ref = float(statistics.median(ref_ms))
total_bytes = (sum(int(np.prod(s)) for s in cfg["input_shapes"]) + sum(int(np.prod(s)) for s in cfg["output_shapes"])) * bpe
bw_gbps = (total_bytes / 1e9) / max(med_custom / 1000.0, 1e-12)

print(json.dumps({
    "status": "PASS",
    "passed": True,
    "fail_closed": True,
    "kernel_name": cfg["kernel_name"],
    "dtype": cfg["dtype"],
    "parity_metrics": {"rmse": rmse, "max_abs_err": max_abs},
    "custom_kernel_median_ms": round(med_custom, 4),
    "reference_median_ms": round(med_ref, 4),
    "speedup_vs_reference": round(med_ref / max(med_custom, 1e-9), 3),
    "effective_bandwidth_gbps": round(bw_gbps, 2),
}))
"""

    payload = json.dumps(
        {
            "kernel_name": kernel_name,
            "msl_source": msl_source,
            "input_names": input_names,
            "output_names": output_names,
            "input_shapes": input_shapes,
            "output_shapes": output_shapes,
            "reference_code": reference_code,
            "grid": resolved_grid,
            "threadgroup": resolved_tg,
            "header": header,
            "dtype": dtype,
            "rmse_tol": rmse_tol,
            "max_abs_tol": max_abs_tol,
            "warmup_iters": warmup_iters,
            "bench_iters": bench_iters,
        }
    )

    try:
        proc = subprocess.run(
            [sys.executable, "-c", worker, payload],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
        stderr = (proc.stderr or "").strip()
        is_hw_blocked = (
            "No Metal device available" in stderr
            or "IOAccelerator" in stderr
            or "Unable to load Metal" in stderr
            or proc.returncode in (-6, 134)
        )
        return {
            "status": "BLOCKED" if is_hw_blocked else "FAIL",
            "passed": False,
            "fail_closed": True,
            "reason": (
                f"Metal IOAccelerator unavailable in current process/sandbox (exit {proc.returncode}): {stderr[:320]}"
                if is_hw_blocked
                else f"Metal kernel worker failed (exit {proc.returncode}): {stderr[:400]}"
            ),
        }
    except subprocess.TimeoutExpired:
        return {
            "status": "FAIL",
            "passed": False,
            "fail_closed": True,
            "reason": f"Metal kernel execution timed out after {timeout_sec}s.",
        }
