"""Core ML Apple Neural Engine (ANE) static readiness audit & live MLComputePlan inspector."""

from __future__ import annotations

import ast
import tempfile
from pathlib import Path
from typing import Any


_ANE_BLOCKER_OPS: dict[str, str] = {
    "nonzero": "Data-dependent output shape forces Core ML execution onto CPU.",
    "masked_select": "Dynamic boolean indexing breaks static ANE graph compilation.",
    "where": "Verify condition and branches are static-shape tensors (no 1-arg nonzero `torch.where(mask)`).",
    "fft": "Complex FFT primitives are unsupported on ANE; keep spectral ops on Metal GPU/MLX.",
    "rfft2": "2D FFT primitives do not run on ANE; split spectral blocks onto Metal GPU/MLX.",
    "irfft2": "Inverse 2D FFT primitives do not run on ANE; keep on Metal GPU/MLX.",
}


def analyze_ane_static_readiness(
    source_code: str,
    input_shape: list[int] | None = None,
) -> dict[str, Any]:
    """Statically inspect PyTorch module source for Apple Neural Engine (ANE) constraints."""
    tree = ast.parse(source_code)
    blockers: list[dict[str, Any]] = []
    advisories: list[dict[str, Any]] = []
    conv2d_count = 0
    conv1x1_count = 0
    linear_count = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fname = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else None
            )
            if fname == "Conv2d":
                conv2d_count += 1
                # Check if kernel_size == 1 or (1, 1)
                is_1x1 = False
                if len(node.args) >= 3 and isinstance(node.args[2], ast.Constant):
                    if node.args[2].value == 1:
                        is_1x1 = True
                for kw in node.keywords:
                    if kw.arg == "kernel_size" and isinstance(kw.value, ast.Constant):
                        if kw.value.value == 1:
                            is_1x1 = True
                if is_1x1:
                    conv1x1_count += 1

            elif fname == "Linear":
                linear_count += 1
                advisories.append(
                    {
                        "line": getattr(node, "lineno", 1),
                        "issue": "nn.Linear detected",
                        "fix": "Replace spatial/token nn.Linear(in_c, out_c) with nn.Conv2d(in_c, out_c, kernel_size=1) over 4D BC1S tensors for peak ANE residency.",
                    }
                )

            elif fname in _ANE_BLOCKER_OPS:
                # Special-case 3-arg static torch.where(cond, x, y), which IS ANE-compatible
                if fname == "where" and len(node.args) == 3:
                    continue
                blockers.append(
                    {
                        "line": getattr(node, "lineno", 1),
                        "op": fname,
                        "reason": _ANE_BLOCKER_OPS[fname],
                    }
                )

        elif isinstance(node, ast.Attribute) and node.attr in {"float64", "double"}:
            blockers.append(
                {
                    "line": getattr(node, "lineno", 1),
                    "op": node.attr,
                    "reason": "ANE executes FP16/INT8 only; float64 tensors fail conversion or fall back to CPU.",
                }
            )

    shape_diagnostics: dict[str, Any] = {}
    if input_shape is not None:
        rank = len(input_shape)
        is_4d = rank == 4
        ch_aligned = (rank >= 2) and (input_shape[1] % 32 == 0 or input_shape[1] <= 4)
        spatial_elems = (
            input_shape[2] * input_shape[3]
            if rank == 4
            else (input_shape[-1] if rank > 0 else 0)
        )
        spatial_aligned = (spatial_elems % 16 == 0) if spatial_elems > 0 else False
        shape_diagnostics = {
            "input_shape": input_shape,
            "is_4d_bchw_or_bc1s": is_4d,
            "channels_aligned_or_stem": ch_aligned,
            "spatial_stride_multiple_of_16": spatial_aligned,
        }
        if not is_4d:
            advisories.append(
                {
                    "line": 1,
                    "issue": f"Input shape rank is {rank}D ({input_shape}), not 4D BC1S/BCHW.",
                    "fix": "Reshape sequence/token tensors to 4D `[B, C, 1, S]` before Core ML export.",
                }
            )
        if not spatial_aligned:
            advisories.append(
                {
                    "line": 1,
                    "issue": f"Spatial volume ({spatial_elems}) is not a multiple of 16.",
                    "fix": "Pad spatial dimensions to fixed tiles (e.g., 64x64, 256x256, 512x512) to avoid ANE line-buffer padding overhead.",
                }
            )

    return {
        "ane_static_ready": len(blockers) == 0,
        "op_counts": {
            "conv2d_total": conv2d_count,
            "conv2d_1x1": conv1x1_count,
            "linear_total": linear_count,
        },
        "shape_diagnostics": shape_diagnostics,
        "blockers": blockers,
        "advisories": advisories,
    }


def profile_ane_placement(
    script_path: str | None = None,
    entrypoint: str | None = None,
    source_code: str | None = None,
    input_shape: list[int] | None = None,
    compute_units: str = "ALL",
) -> dict[str, Any]:
    """Audit Core ML Apple Neural Engine (ANE) operator placement for a PyTorch module.

    Always runs a deterministic static ANE readiness audit first. When `script_path`,
    `entrypoint`, `torch`, and `coremltools` are available in macOS user space, exports a
    temporary FP16 `.mlpackage` and inspects `MLComputePlan` operator device residency across
    `ANE` (NeuralEngine), `GPU`, and `CPU`.
    """
    shape = input_shape or [1, 32, 1, 256]

    if source_code is None and script_path is not None:
        p = Path(script_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Script path does not exist: {p}")
        source_code = p.read_text(encoding="utf-8")

    if source_code is None:
        raise ValueError("Provide either script_path or source_code.")

    static_audit = analyze_ane_static_readiness(source_code=source_code, input_shape=shape)

    if not script_path or not entrypoint:
        return {
            "status": "STATIC_ONLY",
            "reason": "Provide both `script_path` and `entrypoint` to run live coremltools MLComputePlan export.",
            "static_readiness": static_audit,
        }

    try:
        import coremltools as ct  # type: ignore[import-not-found]
        import numpy as np
        import torch  # type: ignore[import-not-found]
    except Exception as exc:
        return {
            "status": "BLOCKED",
            "fail_closed": True,
            "reason": (
                f"Live Core ML ANE compilation unavailable ({exc}). Returning deterministic "
                "static readiness analysis without fabricating ANE placement ratios."
            ),
            "static_readiness": static_audit,
        }

    from .parity_gate import _load_callable_from_script

    fn_or_cls = _load_callable_from_script(script_path, entrypoint)
    model = fn_or_cls() if isinstance(fn_or_cls, type) or not hasattr(fn_or_cls, "eval") else fn_or_cls
    if not isinstance(model, torch.nn.Module):
        return {
            "status": "BLOCKED",
            "fail_closed": True,
            "reason": f"Entrypoint '{entrypoint}' must return a torch.nn.Module for Core ML export.",
            "static_readiness": static_audit,
        }

    model_cpu = model.eval().to(device="cpu", dtype=torch.float32)
    sample = torch.randn(*shape, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(model_cpu, sample)

    cu_map = {
        "ALL": ct.ComputeUnit.ALL,
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
        "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
    }
    target_cu = cu_map.get(compute_units.upper(), ct.ComputeUnit.ALL)

    with tempfile.TemporaryDirectory(prefix="ane_audit_") as tmp_dir:
        pkg_path = Path(tmp_dir) / "candidate.mlpackage"
        mlmodel = ct.convert(
            traced,
            convert_to="mlprogram",
            inputs=[ct.TensorType(name="x", shape=tuple(shape), dtype=np.float16)],
            compute_precision=ct.precision.FLOAT16,
            compute_units=target_cu,
        )
        mlmodel.save(str(pkg_path))

        # Inspect MLComputePlan if available in coremltools >= 8 (macOS 14.4+)
        placement_counts = {"ANE": 0, "GPU": 0, "CPU": 0, "UNKNOWN": 0}
        cpu_fallback_ops: list[dict[str, Any]] = []
        plan_supported = False

        try:
            from coremltools.models.compute_plan import MLComputePlan  # type: ignore[import-not-found]

            compiled_url = mlmodel.get_compiled_model_path()
            if compiled_url:
                plan = MLComputePlan.load_from_path(compiled_url, compute_units=target_cu)
                prog = plan.model_structure.program
                main_fn = prog.functions.get("main")
                if main_fn is not None:
                    plan_supported = True
                    for op in main_fn.block.operations:
                        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                        pref = getattr(usage, "preferred_compute_device", None)
                        dev_cls = type(pref).__name__.lower() if pref is not None else ""
                        if "neuralengine" in dev_cls:
                            placement_counts["ANE"] += 1
                        elif "gpu" in dev_cls:
                            placement_counts["GPU"] += 1
                        elif "cpu" in dev_cls:
                            placement_counts["CPU"] += 1
                            cpu_fallback_ops.append({"op_type": getattr(op, "operator_name", "unknown")})
                        else:
                            placement_counts["UNKNOWN"] += 1
        except Exception:
            plan_supported = False

        total_ops = sum(placement_counts.values())
        ane_ratio = round(100.0 * placement_counts["ANE"] / total_ops, 2) if total_ops > 0 else None

        return {
            "status": "OK" if plan_supported else "EXPORTED_WITHOUT_COMPUTE_PLAN",
            "compute_units": compute_units.upper(),
            "input_shape": shape,
            "compute_plan_supported": plan_supported,
            "placement_counts": placement_counts if plan_supported else None,
            "ane_op_percentage": ane_ratio,
            "cpu_fallback_ops": cpu_fallback_ops[:25],
            "static_readiness": static_audit,
        }
