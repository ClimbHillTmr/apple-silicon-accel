"""User-space FastMCP server exposing the 6 deterministic Apple Silicon acceleration tools."""

from __future__ import annotations

import argparse
from typing import Any, Callable, TypeVar

from .ane_inspector import profile_ane_placement as _profile_ane_placement
from .ast_auditor import audit_pytorch_mps_traps as _audit_pytorch_mps_traps
from .hardware import probe_silicon_roofline as _probe_silicon_roofline
from .metal_kernel_bench import bench_custom_metal_kernel as _bench_custom_metal_kernel
from .parity_gate import verify_numerical_parity as _verify_numerical_parity
from .roofline_bench import benchmark_roofline as _benchmark_roofline

_F = TypeVar("_F", bound=Callable[..., Any])

try:
    from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

    _HAS_MCP_SDK = True
except Exception:  # pragma: no cover - lightweight fallback when `mcp` is not installed yet
    _HAS_MCP_SDK = False

    class FastMCP:  # type: ignore[no-redef]
        """Minimal decorator shim so tool functions remain importable in bare test sandboxes."""

        def __init__(self, name: str, **_: Any) -> None:
            self.name = name
            self.registered_tools: dict[str, Callable[..., Any]] = {}

        def tool(self, name: str | None = None, **_: Any) -> Callable[[_F], _F]:
            def _decorator(fn: _F) -> _F:
                self.registered_tools[name or fn.__name__] = fn
                return fn

            return _decorator

        def run(self, transport: str = "stdio") -> None:
            raise RuntimeError(
                "The 'mcp' Python SDK is required to launch the FastMCP server daemon. "
                f"Install with `uv pip install 'mcp>=1.9.0'` (requested transport={transport!r})."
            )


mcp = FastMCP(
    "apple-silicon-accel",
    instructions=(
        "User-space Apple Silicon acceleration & fail-closed numerical parity server. "
        "Always run `probe_silicon_roofline` and establish a CPU fp32 baseline with "
        "`verify_numerical_parity` before applying PyTorch MPS, MLX mx.compile, custom "
        "Metal shaders, or Core ML ANE optimizations."
    )
    if _HAS_MCP_SDK
    else None,
)


@mcp.tool()
def probe_silicon_roofline(
    working_set_mib_per_sample: float | None = None,
    micro_batch_size: int | None = None,
) -> dict[str, Any]:
    """Probe Mac chip generation (M1-M5), CPU/GPU/ANE cores, unified memory bandwidth, SLC cache, thermal state, and ANE vs. GPU+ANE co-execution bandwidth gate.

    Args:
        working_set_mib_per_sample: Optional per-sample activation working set in MiB to compute an SLC-safe micro-batch recommendation and co-execution contention gate.
        micro_batch_size: Optional explicit packet batch size B to evaluate against 0.5x SLC and the 200 GB/s dual-engine memory bandwidth floor.
    """
    return _probe_silicon_roofline(
        working_set_mib_per_sample=working_set_mib_per_sample,
        micro_batch_size=micro_batch_size,
    )


@mcp.tool()
def audit_pytorch_mps_traps(
    target_path: str | None = None,
    source_code: str | None = None,
    working_set_mib_per_sample: float | None = None,
    estimated_slc_mib: float = 12.0,
    runtime_entrypoint: str | None = None,
    runtime_input_shapes: list[list[int]] | None = None,
) -> dict[str, Any]:
    """Scan Python files/directories (static AST) and optional live `forward()` execution (`guard_mps_runtime`) for PyTorch MPS, Metal, and ANE traps.

    Detects non-contiguous sliced weights in F.conv2d/F.linear (MPS001), GroupNorm + channels_last
    thrashing (MPS002), eager MPS bfloat16 autocast ping-pong (MPS003), inner-loop/forward `.item()`/`.cpu()`
    sync stalls (MPS004), float64 incompatibility (MPS005), non-32-aligned SIMD channels (SIMD001),
    and Spatial Linear -> 1x1 Conv2d ANE rewrite candidates (ANE001).
    """
    return _audit_pytorch_mps_traps(
        target_path=target_path,
        source_code=source_code,
        working_set_mib_per_sample=working_set_mib_per_sample,
        estimated_slc_mib=estimated_slc_mib,
        runtime_entrypoint=runtime_entrypoint,
        runtime_input_shapes=runtime_input_shapes,
    )


@mcp.tool()
def verify_numerical_parity(
    reference_npy_path: str | None = None,
    candidate_npy_path: str | None = None,
    script_path: str | None = None,
    reference_entrypoint: str | None = None,
    candidate_entrypoint: str | None = None,
    candidate_backend: str = "mps_fp32",
    input_shapes: list[list[int]] | None = None,
    seed: int = 42,
    rmse_tol: float = 1e-3,
    max_abs_tol: float = 1e-2,
) -> dict[str, Any]:
    """Fail-closed numerical parity gate comparing candidate MPS/MLX/ANE outputs against CPU float32.

    Compares either saved `.npy`/`.npz` artifacts or live Python script entrypoints, reporting RMSE,
    max absolute error, cosine similarity, per-channel RMSE, and first divergent coordinates.
    """
    return _verify_numerical_parity(
        reference_npy_path=reference_npy_path,
        candidate_npy_path=candidate_npy_path,
        script_path=script_path,
        reference_entrypoint=reference_entrypoint,
        candidate_entrypoint=candidate_entrypoint,
        candidate_backend=candidate_backend,
        input_shapes=input_shapes,
        seed=seed,
        rmse_tol=rmse_tol,
        max_abs_tol=max_abs_tol,
    )


@mcp.tool()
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
    """Benchmark CPU, PyTorch MPS, and MLX (`mx.compile`) in isolated warmed-up subprocesses against the chip's physical compute & bandwidth Roofline."""
    return _benchmark_roofline(
        backends=backends,
        preset=preset,
        matrix_dim=matrix_dim,
        script_path=script_path,
        entrypoint=entrypoint,
        input_shapes=input_shapes,
        estimated_flops_per_call=estimated_flops_per_call,
        estimated_bytes_per_call=estimated_bytes_per_call,
        warmup_iters=warmup_iters,
        bench_iters=bench_iters,
    )


@mcp.tool()
def profile_ane_placement(
    script_path: str | None = None,
    entrypoint: str | None = None,
    source_code: str | None = None,
    input_shape: list[int] | None = None,
    input_shapes: list[list[int]] | None = None,
    compute_units: str = "ALL",
    working_set_mib: float | None = None,
    chip_brand: str | None = None,
) -> dict[str, Any]:
    """Audit PyTorch modules for Core ML Apple Neural Engine (ANE) static readiness, MIL op histogram, FP16 parity, live MLComputePlan residency, and SLC/DRAM bandwidth-gated co-execution strategy."""
    return _profile_ane_placement(
        script_path=script_path,
        entrypoint=entrypoint,
        source_code=source_code,
        input_shape=input_shape,
        input_shapes=input_shapes,
        compute_units=compute_units,
        working_set_mib=working_set_mib,
        chip_brand=chip_brand,
    )


@mcp.tool()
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
) -> dict[str, Any]:
    """JIT-compile an `mx.fast.metal_kernel` MSL shader in an isolated worker, enforce fail-closed numerical parity against `reference_code`, and benchmark latency & memory bandwidth."""
    return _bench_custom_metal_kernel(
        kernel_name=kernel_name,
        msl_source=msl_source,
        input_names=input_names,
        output_names=output_names,
        input_shapes=input_shapes,
        output_shapes=output_shapes,
        reference_code=reference_code,
        grid=grid,
        threadgroup=threadgroup,
        header=header,
        dtype=dtype,
        rmse_tol=rmse_tol,
        max_abs_tol=max_abs_tol,
        warmup_iters=warmup_iters,
        bench_iters=bench_iters,
    )


CORE_TOOL_NAMES: tuple[str, ...] = (
    "probe_silicon_roofline",
    "audit_pytorch_mps_traps",
    "verify_numerical_parity",
    "benchmark_roofline",
    "profile_ane_placement",
    "bench_custom_metal_kernel",
)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for `apple-silicon-accel-mcp`."""
    parser = argparse.ArgumentParser(
        prog="apple-silicon-accel-mcp",
        description="User-space FastMCP server for Apple Silicon Roofline acceleration & parity verification.",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "sse"),
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument(
        "--dump-probe",
        action="store_true",
        help="Run `probe_silicon_roofline()` once, print JSON to stdout, and exit.",
    )
    args = parser.parse_args(argv)

    if args.dump_probe:
        import json

        print(json.dumps(probe_silicon_roofline(), indent=2, ensure_ascii=False))
        return

    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
