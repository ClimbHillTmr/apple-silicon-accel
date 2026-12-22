"""apple-silicon-accel: User-Space FastMCP Server & Fail-Closed Roofline Toolkit."""

from __future__ import annotations

__version__ = "0.1.0"

from .ane_inspector import profile_ane_placement
from .ast_auditor import (
    MPS_RULE_CATALOG,
    MpsRuleSpec,
    _parse_torch_version,
    audit_pytorch_mps_traps,
    check_weight_stride_geometry,
)
from .hardware import (
    compute_slc_micro_batch,
    evaluate_coexecution_bandwidth_gate,
    probe_silicon_roofline,
)
from .metal_kernel_bench import bench_custom_metal_kernel
from .parity_gate import compare_arrays_fail_closed, verify_numerical_parity
from .roofline_bench import benchmark_roofline
from .runtime_guard import (
    MpsRuntimeGuard,
    MpsRuntimeTrapError,
    RuntimeTrapFinding,
    guard_mps_runtime,
)

__all__ = [
    "MPS_RULE_CATALOG",
    "MpsRuleSpec",
    "MpsRuntimeGuard",
    "MpsRuntimeTrapError",
    "RuntimeTrapFinding",
    "__version__",
    "_parse_torch_version",
    "audit_pytorch_mps_traps",
    "bench_custom_metal_kernel",
    "benchmark_roofline",
    "check_weight_stride_geometry",
    "compare_arrays_fail_closed",
    "compute_slc_micro_batch",
    "evaluate_coexecution_bandwidth_gate",
    "guard_mps_runtime",
    "probe_silicon_roofline",
    "profile_ane_placement",
    "verify_numerical_parity",
]
