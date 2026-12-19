"""apple-silicon-accel: User-Space FastMCP Server & Fail-Closed Roofline Toolkit."""

from __future__ import annotations

__version__ = "0.1.0"

from .ane_inspector import profile_ane_placement
from .ast_auditor import audit_pytorch_mps_traps, check_weight_stride_geometry
from .hardware import compute_slc_micro_batch, probe_silicon_roofline
from .metal_kernel_bench import bench_custom_metal_kernel
from .parity_gate import compare_arrays_fail_closed, verify_numerical_parity
from .roofline_bench import benchmark_roofline

__all__ = [
    "__version__",
    "audit_pytorch_mps_traps",
    "bench_custom_metal_kernel",
    "benchmark_roofline",
    "check_weight_stride_geometry",
    "compare_arrays_fail_closed",
    "compute_slc_micro_batch",
    "probe_silicon_roofline",
    "profile_ane_placement",
    "verify_numerical_parity",
]
