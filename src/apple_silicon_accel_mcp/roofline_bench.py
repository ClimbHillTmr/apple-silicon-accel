"""Isolated warm-up & steady-state Roofline profiler for CPU, PyTorch MPS, and MLX."""

from __future__ import annotations

import json
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .hardware import lookup_chip_roofline_spec, probe_silicon_roofline, query_macos_thermal_state


def compute_roofline_metrics(
    latencies_ms: list[float],
    flops_per_call: float,
    bytes_transferred_per_call: float,
    peak_tflops: float,
    peak_bandwidth_gbps: float,
    baseline_cpu_median_ms: float | None = None,
) -> dict[str, Any]:
    """Calculate Roofline attainment, arithmetic intensity, and bottleneck regime."""
    if not latencies_ms:
        raise ValueError("latencies_ms must contain at least one measurement.")

    sorted_ms = sorted(float(v) for v in latencies_ms)
    median_ms = float(statistics.median(sorted_ms))
    p95_idx = min(len(sorted_ms) - 1, max(0, int(round(0.95 * (len(sorted_ms) - 1)))))
    p95_ms = sorted_ms[p95_idx]
    q25 = sorted_ms[max(0, len(sorted_ms) // 4)]
    q75 = sorted_ms[min(len(sorted_ms) - 1, (3 * len(sorted_ms)) // 4)]
    iqr_ms = max(0.0, q75 - q25)

    sec = max(median_ms / 1000.0, 1e-12)
    achieved_tflops = (flops_per_call / 1e12) / sec if flops_per_call > 0 else 0.0
    achieved_bw_gbps = (
        (bytes_transferred_per_call / 1e9) / sec if bytes_transferred_per_call > 0 else 0.0
    )

    arith_intensity = (
        flops_per_call / bytes_transferred_per_call
        if (flops_per_call > 0 and bytes_transferred_per_call > 0)
        else 0.0
    )
    ridge_point = (peak_tflops * 1000.0) / max(peak_bandwidth_gbps, 1e-9)

    # Roofline ceiling at this arithmetic intensity: min(Peak TFLOP/s, AI * Peak BW)
    attainable_tflops = (
        min(peak_tflops, (arith_intensity * peak_bandwidth_gbps) / 1000.0)
        if arith_intensity > 0
        else peak_tflops
    )
    roofline_ceiling_pct = (
        min(100.0, round(100.0 * achieved_tflops / max(attainable_tflops, 1e-12), 2))
        if flops_per_call > 0
        else 0.0
    )
    compute_peak_pct = (
        round(100.0 * achieved_tflops / max(peak_tflops, 1e-12), 2)
        if flops_per_call > 0
        else 0.0
    )
    bandwidth_peak_pct = (
        round(100.0 * achieved_bw_gbps / max(peak_bandwidth_gbps, 1e-12), 2)
        if bytes_transferred_per_call > 0
        else 0.0
    )

    regime = (
        "memory_bandwidth_bound"
        if (arith_intensity > 0 and arith_intensity < ridge_point)
        else "compute_bound"
        if arith_intensity >= ridge_point and arith_intensity > 0
        else "uncalibrated_workload"
    )

    speedup = (
        round(baseline_cpu_median_ms / max(median_ms, 1e-9), 3)
        if baseline_cpu_median_ms is not None
        else None
    )

    return {
        "median_latency_ms": round(median_ms, 4),
        "p95_latency_ms": round(p95_ms, 4),
        "iqr_latency_ms": round(iqr_ms, 4),
        "achieved_tflops": round(achieved_tflops, 4),
        "achieved_bandwidth_gbps": round(achieved_bw_gbps, 3),
        "arithmetic_intensity_flops_per_byte": round(arith_intensity, 3),
        "chip_ridge_point_flops_per_byte": round(ridge_point, 3),
        "attainable_roofline_tflops": round(attainable_tflops, 4),
        "roofline_attainment_pct": roofline_ceiling_pct,
        "peak_compute_utilization_pct": compute_peak_pct,
        "peak_bandwidth_utilization_pct": bandwidth_peak_pct,
        "bottleneck_regime": regime,
        "speedup_vs_cpu": speedup,
    }


def _current_rss_mib() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS returns ru_maxrss in bytes; Linux returns KiB
    divisor = float(1024 * 1024) if sys.platform == "darwin" else 1024.0
    return round(usage / divisor, 2)


def _run_numpy_cpu_preset(
    preset: str,
    matrix_dim: int,
    warmup_iters: int,
    bench_iters: int,
) -> tuple[list[float], float, float]:
    """Run built-in pure NumPy float32 CPU reference preset."""
    rng = np.random.default_rng(0)
    if preset == "matmul":
        n = int(matrix_dim)
        a = rng.standard_normal((n, n), dtype=np.float32)
        b = rng.standard_normal((n, n), dtype=np.float32)
        flops = 2.0 * (n**3)
        bytes_moved = 3.0 * (n**2) * 4.0

        for _ in range(warmup_iters):
            _ = a @ b
        times_ms: list[float] = []
        for _ in range(bench_iters):
            t0 = time.perf_counter()
            _ = a @ b
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        return times_ms, flops, bytes_moved

    if preset == "groupnorm_silu_film":
        # Bandwidth-bound spatial block: (B=2, C=32, H=256, W=256)
        shape = (2, 32, 256, 256)
        groups = 8
        x = rng.standard_normal(shape, dtype=np.float32)
        gamma = rng.standard_normal((2, 32, 1, 1), dtype=np.float32) * 0.1
        beta = rng.standard_normal((2, 32, 1, 1), dtype=np.float32) * 0.1
        elems = float(np.prod(shape))
        # GroupNorm (~8 FLOPs/elem) + FiLM (2 FLOPs/elem) + SiLU (~4 FLOPs/elem)
        flops = 14.0 * elems
        # Unfused read+write across 3 ops ~ 6 passes * 4 bytes; minimal theoretical is 2 passes
        bytes_moved = 2.0 * elems * 4.0

        def _op() -> np.ndarray:
            xg = x.reshape(2, groups, 32 // groups, 256, 256)
            mean = xg.mean(axis=(2, 3, 4), keepdims=True)
            var = xg.var(axis=(2, 3, 4), keepdims=True)
            normed = ((xg - mean) / np.sqrt(var + 1e-5)).reshape(shape)
            mod = normed * (1.0 + gamma) + beta
            return mod / (1.0 + np.exp(-mod))

        for _ in range(warmup_iters):
            _ = _op()
        times_ms = []
        for _ in range(bench_iters):
            t0 = time.perf_counter()
            _ = _op()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        return times_ms, flops, bytes_moved

    raise ValueError(f"Unknown preset '{preset}'. Supported presets: 'matmul', 'groupnorm_silu_film'.")


def _run_subprocess_backend_preset(
    backend: str,
    preset: str,
    matrix_dim: int,
    warmup_iters: int,
    bench_iters: int,
) -> dict[str, Any]:
    """Run PyTorch MPS or MLX preset inside an isolated child process."""
    worker_code = """
import json, sys, time
cfg = json.loads(sys.argv[1])
backend = cfg["backend"]
preset = cfg["preset"]
n = int(cfg["matrix_dim"])
warmup = int(cfg["warmup_iters"])
iters = int(cfg["bench_iters"])

if backend.startswith("mps"):
    import torch
    if not torch.backends.mps.is_available():
        print(json.dumps({"status": "BLOCKED", "reason": "torch.backends.mps.is_available() is False"}))
        sys.exit(0)
    dtype = torch.float16 if "fp16" in backend else torch.bfloat16 if "bf16" in backend else torch.float32
    bpe = 2.0 if dtype != torch.float32 else 4.0
    if preset == "matmul":
        a = torch.randn((n, n), device="mps", dtype=dtype)
        b = torch.randn((n, n), device="mps", dtype=dtype)
        flops = 2.0 * (n ** 3)
        bytes_moved = 3.0 * (n ** 2) * bpe
        fn = lambda: torch.matmul(a, b)
    else:
        x = torch.randn((2, 32, 256, 256), device="mps", dtype=dtype)
        gn = torch.nn.GroupNorm(8, 32).to(device="mps", dtype=dtype)
        gamma = torch.randn((2, 32, 1, 1), device="mps", dtype=dtype) * 0.1
        beta = torch.randn((2, 32, 1, 1), device="mps", dtype=dtype) * 0.1
        elems = 2.0 * 32 * 256 * 256
        flops = 14.0 * elems
        bytes_moved = 2.0 * elems * bpe
        fn = lambda: torch.nn.functional.silu(gn(x) * (1.0 + gamma) + beta)
    for _ in range(warmup):
        _ = fn()
    torch.mps.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = fn()
        torch.mps.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    peak_mib = round(torch.mps.driver_allocated_memory() / (1024 * 1024), 2)
    print(json.dumps({"status": "OK", "latencies_ms": times, "flops": flops, "bytes": bytes_moved, "peak_memory_mib": peak_mib}))
elif backend.startswith("mlx"):
    import mlx.core as mx
    import mlx.nn as nn
    dtype = mx.float16 if "fp16" in backend else mx.bfloat16 if "bf16" in backend else mx.float32
    bpe = 2.0 if dtype != mx.float32 else 4.0
    if preset == "matmul":
        a = mx.random.normal((n, n)).astype(dtype)
        b = mx.random.normal((n, n)).astype(dtype)
        mx.eval(a, b)
        flops = 2.0 * (n ** 3)
        bytes_moved = 3.0 * (n ** 2) * bpe
        fn = mx.compile(lambda x, y: x @ y)
        run = lambda: mx.eval(fn(a, b))
    else:
        x = mx.random.normal((2, 256, 256, 32)).astype(dtype)
        gn = nn.GroupNorm(8, 32, pytorch_compatible=True)
        gn.apply(lambda p: p.astype(dtype))
        gamma = (mx.random.normal((2, 1, 1, 32)) * 0.1).astype(dtype)
        beta = (mx.random.normal((2, 1, 1, 32)) * 0.1).astype(dtype)
        mx.eval(x, gamma, beta)
        elems = 2.0 * 32 * 256 * 256
        flops = 14.0 * elems
        bytes_moved = 2.0 * elems * bpe
        step = mx.compile(lambda inp, g, b: nn.silu(gn(inp) * (1.0 + g) + b))
        run = lambda: mx.eval(step(x, gamma, beta))
    for _ in range(warmup):
        run()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        run()
        times.append((time.perf_counter() - t0) * 1000.0)
    peak_bytes = mx.get_peak_memory() if hasattr(mx, "get_peak_memory") else mx.metal.get_peak_memory()
    print(json.dumps({"status": "OK", "latencies_ms": times, "flops": flops, "bytes": bytes_moved, "peak_memory_mib": round(peak_bytes / (1024 * 1024), 2)}))
else:
    print(json.dumps({"status": "BLOCKED", "reason": f"Unsupported preset backend: {backend}"}))
"""
    payload = json.dumps(
        {
            "backend": backend,
            "preset": preset,
            "matrix_dim": matrix_dim,
            "warmup_iters": warmup_iters,
            "bench_iters": bench_iters,
        }
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", worker_code, payload],
            capture_output=True,
            text=True,
            timeout=60.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
        stderr = (proc.stderr or "").strip()
        return {
            "status": "BLOCKED",
            "reason": f"Subprocess exited with {proc.returncode}: {stderr[:300]}",
        }
    except Exception as exc:
        return {"status": "BLOCKED", "reason": str(exc)}


def _benchmark_user_script_entrypoint(
    script_path: str,
    entrypoint: str,
    input_shapes: list[list[int]],
    warmup_iters: int,
    bench_iters: int,
) -> dict[str, Any]:
    """Benchmark a user Python callable in an isolated subprocess."""
    resolved = str(Path(script_path).expanduser().resolve())
    worker_code = """
import importlib.util, json, resource, sys, time
import numpy as np

cfg = json.loads(sys.argv[1])
path = cfg["script_path"]
entry = cfg["entrypoint"]
shapes = cfg["input_shapes"]
warmup = int(cfg["warmup_iters"])
iters = int(cfg["bench_iters"])

spec = importlib.util.spec_from_file_location("_bench_target", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
fn_or_cls = getattr(mod, entry)
target = fn_or_cls() if isinstance(fn_or_cls, type) else fn_or_cls

rng = np.random.default_rng(42)
inputs = [rng.standard_normal(tuple(s)).astype(np.float32) for s in shapes]

def _sync(out):
    if hasattr(out, "device") and getattr(out.device, "type", "") == "mps":
        import torch
        torch.mps.synchronize()
    elif type(out).__module__.startswith("mlx"):
        import mlx.core as mx
        mx.eval(out)

for _ in range(warmup):
    _sync(target(*inputs))

times = []
for _ in range(iters):
    t0 = time.perf_counter()
    res = target(*inputs)
    _sync(res)
    times.append((time.perf_counter() - t0) * 1000.0)

rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
div = float(1024 * 1024) if sys.platform == "darwin" else 1024.0
print(json.dumps({"status": "OK", "latencies_ms": times, "peak_memory_mib": round(rss / div, 2)}))
"""
    payload = json.dumps(
        {
            "script_path": resolved,
            "entrypoint": entrypoint,
            "input_shapes": input_shapes,
            "warmup_iters": warmup_iters,
            "bench_iters": bench_iters,
        }
    )
    proc = subprocess.run(
        [sys.executable, "-c", worker_code, payload],
        capture_output=True,
        text=True,
        timeout=120.0,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return json.loads(proc.stdout.strip().splitlines()[-1])
    stderr = (proc.stderr or "").strip()
    return {
        "status": "BLOCKED",
        "reason": f"User entrypoint benchmark failed (exit {proc.returncode}): {stderr[:320]}",
    }


def benchmark_roofline(
    backends: list[str] | None = None,
    preset: str = "groupnorm_silu_film",
    matrix_dim: int = 1024,
    script_path: str | None = None,
    entrypoint: str | None = None,
    input_shapes: list[list[int]] | None = None,
    estimated_flops_per_call: float = 0.0,
    estimated_bytes_per_call: float = 0.0,
    warmup_iters: int = 3,
    bench_iters: int = 10,
) -> dict[str, Any]:
    """Benchmark candidate Apple Silicon backends against physical compute & bandwidth Roofline."""
    hw = probe_silicon_roofline()
    chip_brand = hw["platform"]["chip_brand"]
    gpu_cores = hw["accelerators"]["gpu_cores"]
    spec = lookup_chip_roofline_spec(chip_brand, gpu_cores=gpu_cores)
    peak_fp32_tflops = hw["accelerators"]["gpu_peak_fp32_tflops"]
    peak_fp16_tflops = hw["accelerators"]["gpu_peak_fp16_tflops"]
    peak_bw_gbps = hw["unified_memory_roofline"]["peak_bandwidth_gbps"]

    thermal_before = query_macos_thermal_state()
    results: dict[str, Any] = {}

    if script_path and entrypoint:
        shapes = input_shapes or [[1, 8, 64, 64]]
        run_res = _benchmark_user_script_entrypoint(
            script_path=script_path,
            entrypoint=entrypoint,
            input_shapes=shapes,
            warmup_iters=warmup_iters,
            bench_iters=bench_iters,
        )
        if run_res.get("status") == "OK":
            metrics = compute_roofline_metrics(
                latencies_ms=run_res["latencies_ms"],
                flops_per_call=estimated_flops_per_call,
                bytes_transferred_per_call=estimated_bytes_per_call,
                peak_tflops=peak_fp16_tflops,
                peak_bandwidth_gbps=peak_bw_gbps,
            )
            metrics["peak_memory_mib"] = run_res.get("peak_memory_mib")
            results[entrypoint] = {"status": "OK", **metrics}
        else:
            results[entrypoint] = run_res
    else:
        target_backends = backends or ["cpu_fp32", "mps_fp32", "mps_fp16", "mlx_fp16", "mlx_bf16"]
        cpu_baseline_ms: float | None = None

        for b_name in target_backends:
            b_lower = b_name.lower()
            is_half = ("fp16" in b_lower) or ("bf16" in b_lower)
            peak_tf = peak_fp16_tflops if is_half else peak_fp32_tflops

            if b_lower.startswith("cpu"):
                times_ms, flops, bytes_moved = _run_numpy_cpu_preset(
                    preset=preset,
                    matrix_dim=matrix_dim,
                    warmup_iters=warmup_iters,
                    bench_iters=bench_iters,
                )
                metrics = compute_roofline_metrics(
                    latencies_ms=times_ms,
                    flops_per_call=flops,
                    bytes_transferred_per_call=bytes_moved,
                    peak_tflops=peak_fp32_tflops,
                    peak_bandwidth_gbps=peak_bw_gbps,
                    baseline_cpu_median_ms=times_ms[len(times_ms) // 2],
                )
                cpu_baseline_ms = metrics["median_latency_ms"]
                metrics["speedup_vs_cpu"] = 1.0
                metrics["peak_memory_mib"] = _current_rss_mib()
                results[b_name] = {"status": "OK", **metrics}
            else:
                sub = _run_subprocess_backend_preset(
                    backend=b_lower,
                    preset=preset,
                    matrix_dim=matrix_dim,
                    warmup_iters=warmup_iters,
                    bench_iters=bench_iters,
                )
                if sub.get("status") == "OK":
                    metrics = compute_roofline_metrics(
                        latencies_ms=sub["latencies_ms"],
                        flops_per_call=float(sub["flops"]),
                        bytes_transferred_per_call=float(sub["bytes"]),
                        peak_tflops=peak_tf,
                        peak_bandwidth_gbps=peak_bw_gbps,
                        baseline_cpu_median_ms=cpu_baseline_ms,
                    )
                    metrics["peak_memory_mib"] = sub.get("peak_memory_mib")
                    results[b_name] = {"status": "OK", **metrics}
                else:
                    results[b_name] = sub

    thermal_after = query_macos_thermal_state()
    return {
        "chip_brand": chip_brand,
        "metal_family": spec.metal_family,
        "peak_fp32_tflops": peak_fp32_tflops,
        "peak_fp16_tflops": peak_fp16_tflops,
        "peak_bandwidth_gbps": peak_bw_gbps,
        "thermal_before": thermal_before,
        "thermal_after": thermal_after,
        "thermal_warning": (
            "Sustained thermal throttling detected (thermalState >= 2). Allow passive chassis "
            "cooldown before comparing tight micro-benchmarks."
            if (thermal_before["is_throttling"] or thermal_after["is_throttling"])
            else None
        ),
        "mode": "user_script" if (script_path and entrypoint) else f"preset:{preset}",
        "results": results,
    }
