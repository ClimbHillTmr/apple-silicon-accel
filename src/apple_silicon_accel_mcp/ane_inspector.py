"""Core ML Apple Neural Engine (ANE) static readiness audit, bandwidth contention gate & live MLComputePlan inspector."""

from __future__ import annotations

import ast
import math
import tempfile
from pathlib import Path
from typing import Any

from .hardware import (
    _sysctl_str,
    evaluate_coexecution_bandwidth_gate,
    lookup_chip_roofline_spec,
)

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
    groupnorm_count = 0
    max_conv_channels = 0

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
                for idx_arg in (0, 1):
                    if len(node.args) > idx_arg and isinstance(node.args[idx_arg], ast.Constant):
                        val = node.args[idx_arg].value
                        if isinstance(val, int) and val > max_conv_channels:
                            max_conv_channels = val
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
                        "fix": "Replace spatial/token nn.Linear(in_c, out_c) with nn.Conv2d(in_c, out_c, kernel_size=1) over 4D BC1S tensors (or pre-fold static FiLM projections) for peak ANE residency.",
                    }
                )

            elif fname in {"GroupNorm", "group_norm"}:
                groupnorm_count += 1
                advisories.append(
                    {
                        "line": getattr(node, "lineno", 1),
                        "issue": "nn.GroupNorm lowers to 5D [B, G, C//G, H, W] reshape + reduce_mean in Core ML MIL",
                        "fix": "For Core ML ANE export, implement GroupNorm in strictly 4D `[B, G, C//G, H*W]` layout and fold FiLM `(1 + scale), shift` into its affine weights.",
                    }
                )

            elif fname in _ANE_BLOCKER_OPS:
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
            "groupnorm_total": groupnorm_count,
            "max_conv_channels": max_conv_channels,
        },
        "shape_diagnostics": shape_diagnostics,
        "blockers": blockers,
        "advisories": advisories,
    }


def estimate_fp16_working_set_mib(
    input_shapes: list[list[int]],
    op_counts: dict[str, int],
) -> float:
    """Estimate peak active FP16 working-set footprint in MiB from tensor shapes and conv width.

    Accounts for ping-pong intermediate activations (and UNet full-resolution skip buffers when
    multiple convolutions are present) at 2 bytes per FP16 element.
    """
    primary = input_shapes[0] if input_shapes else [1, 32, 1, 256]
    batch = max(1, int(primary[0])) if len(primary) >= 1 else 1
    in_c = max(1, int(primary[1])) if len(primary) >= 2 else 32
    spatial = math.prod(max(1, int(d)) for d in primary[2:]) if len(primary) > 2 else 256

    conv_total = int(op_counts.get("conv2d_total", 0))
    max_conv_c = int(op_counts.get("max_conv_channels", 0))
    if conv_total >= 4:
        active_c = max(in_c, min(max_conv_c, 64) if max_conv_c > 0 else 48)
        live_buffers = 2.0
    else:
        active_c = max(in_c, max_conv_c, 32)
        live_buffers = 2.0

    est_bytes = batch * active_c * spatial * 2.0 * live_buffers
    raw_input_bytes = sum(math.prod(max(1, int(d)) for d in s) * 2.0 for s in input_shapes)
    return max(0.01, round(max(est_bytes, raw_input_bytes * 2.0) / (1024.0 * 1024.0), 3))


def _build_coexecution_recommendation(
    resolved_shapes: list[list[int]],
    static_audit: dict[str, Any],
    working_set_mib: float | None,
    chip_brand: str | None,
) -> dict[str, Any]:
    detected_brand = chip_brand or _sysctl_str("machdep.cpu.brand_string") or "Apple M4"
    spec = lookup_chip_roofline_spec(detected_brand)
    eff_ws_mib = (
        working_set_mib
        if (working_set_mib is not None and working_set_mib > 0)
        else estimate_fp16_working_set_mib(resolved_shapes, static_audit.get("op_counts", {}))
    )
    gate = evaluate_coexecution_bandwidth_gate(spec=spec, working_set_mib=eff_ws_mib)
    gate["working_set_source"] = "explicit" if (working_set_mib is not None and working_set_mib > 0) else "estimated_from_shape"
    gate["target_chip"] = f"Apple {spec.family} {spec.tier}"
    return gate


def _export_pytorch_for_coreml(torch: Any, model_cpu: Any, sample_inputs: tuple[Any, ...]) -> Any:
    """Export PyTorch model via `torch.export` (primary across PyTorch 2.7-2.16+; legacy `torch.jit` removed in 2.16)."""
    export_mod = getattr(torch, "export", None)
    export_fn = getattr(export_mod, "export", None) if export_mod is not None else None
    if callable(export_fn):
        try:
            exported = export_fn(model_cpu, sample_inputs)
            if hasattr(exported, "run_decompositions"):
                exported = exported.run_decompositions({})
            return exported
        except Exception:
            jit_mod = getattr(torch, "jit", None)
            trace_fn = getattr(jit_mod, "trace", None) if jit_mod is not None else None
            if callable(trace_fn):
                return trace_fn(model_cpu, sample_inputs)
            raise
    jit_mod = getattr(torch, "jit", None)
    trace_fn = getattr(jit_mod, "trace", None) if jit_mod is not None else None
    if callable(trace_fn):
        return trace_fn(model_cpu, sample_inputs)
    raise RuntimeError(f"PyTorch {torch.__version__} exposes no supported AOT export frontend (`torch.export`).")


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
    """Audit Core ML Apple Neural Engine (ANE) operator placement and bandwidth-gated co-execution strategy.

    Always runs a deterministic static ANE readiness audit and Unified-Memory SLC/DRAM contention
    gate first. When `script_path`, `entrypoint`, `torch`, and `coremltools` are available, exports
    a temporary FP16 `.mlpackage` (`macOS14` target), extracts the MIL op histogram, checks FP16
    numerical parity against CPU `float32`, and inspects `MLComputePlan` residency across `ANE`, `GPU`, and `CPU`.
    """
    resolved_shapes = input_shapes or ([input_shape] if input_shape else [[1, 32, 1, 256]])
    primary_shape = resolved_shapes[0]

    if source_code is None and script_path is not None:
        p = Path(script_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Script path does not exist: {p}")
        source_code = p.read_text(encoding="utf-8")

    if source_code is None:
        raise ValueError("Provide either script_path or source_code.")

    static_audit = analyze_ane_static_readiness(source_code=source_code, input_shape=primary_shape)
    coexec_rec = _build_coexecution_recommendation(
        resolved_shapes=resolved_shapes,
        static_audit=static_audit,
        working_set_mib=working_set_mib,
        chip_brand=chip_brand,
    )

    if not script_path or not entrypoint:
        return {
            "status": "STATIC_ONLY",
            "reason": "Provide both `script_path` and `entrypoint` to run live coremltools MLComputePlan export.",
            "static_readiness": static_audit,
            "coexecution_recommendation": coexec_rec,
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
            "coexecution_recommendation": coexec_rec,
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
            "coexecution_recommendation": coexec_rec,
        }

    torch.manual_seed(42)
    model_cpu = model.eval().to(device="cpu", dtype=torch.float32)
    samples = tuple(torch.randn(*s, dtype=torch.float32) for s in resolved_shapes)
    with torch.no_grad():
        ref_out = model_cpu(*samples)
        exported_prog = _export_pytorch_for_coreml(torch, model_cpu, samples)

    cu_map = {
        "ALL": ct.ComputeUnit.ALL,
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
        "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
    }
    target_cu = cu_map.get(compute_units.upper(), ct.ComputeUnit.ALL)
    deploy_target = getattr(ct.target, "macOS14", None)

    with tempfile.TemporaryDirectory(prefix="ane_audit_") as tmp_dir:
        pkg_path = Path(tmp_dir) / "candidate.mlpackage"
        convert_kwargs: dict[str, Any] = {
            "convert_to": "mlprogram",
            "compute_precision": ct.precision.FLOAT16,
            "compute_units": target_cu,
        }
        if deploy_target is not None:
            convert_kwargs["minimum_deployment_target"] = deploy_target
        jit_mod = getattr(torch, "jit", None)
        script_cls = getattr(jit_mod, "ScriptModule", None) if jit_mod is not None else None
        if isinstance(script_cls, type) and isinstance(exported_prog, script_cls):
            convert_kwargs["inputs"] = [
                ct.TensorType(name=f"in_{i}", shape=tuple(s), dtype=np.float32)
                for i, s in enumerate(resolved_shapes)
            ]

        mlmodel = ct.convert(exported_prog, **convert_kwargs)
        mlmodel.save(str(pkg_path))

        # Extract MIL op histogram
        mil_op_histogram: dict[str, int] = {}
        try:
            prog = getattr(mlmodel, "_mil_program", None)
            if prog is not None:
                for fn in prog.functions.values():
                    for op in fn.operations:
                        if op.op_type != "const":
                            mil_op_histogram[op.op_type] = mil_op_histogram.get(op.op_type, 0) + 1
        except Exception:
            pass

        # Optional FP16 Core ML prediction parity check against PyTorch CPU fp32
        fp16_parity_rmse: float | None = None
        try:
            spec_inputs = [inp.name for inp in mlmodel.get_spec().description.input]
            feed = {name: samples[idx].numpy() for idx, name in enumerate(spec_inputs)}
            pred_dict = mlmodel.predict(feed)
            pred_arr = np.asarray(next(iter(pred_dict.values())), dtype=np.float32)
            ref_arr = ref_out.detach().cpu().numpy().astype(np.float32)
            if pred_arr.shape == ref_arr.shape:
                fp16_parity_rmse = float(np.sqrt(np.mean((pred_arr - ref_arr) ** 2)))
        except Exception:
            fp16_parity_rmse = None

        placement_counts = {"ANE": 0, "GPU": 0, "CPU": 0, "UNKNOWN": 0}
        cpu_fallback_ops: dict[str, int] = {}
        ane_resident_ops: dict[str, int] = {}
        plan_supported = False

        try:
            from coremltools.models.compute_plan import MLComputePlan  # type: ignore[import-not-found]

            compiled_url = mlmodel.get_compiled_model_path()
            if compiled_url:
                plan = MLComputePlan.load_from_path(compiled_url, compute_units=target_cu)
                c_prog = plan.model_structure.program
                main_fn = c_prog.functions.get("main")
                if main_fn is not None:
                    plan_supported = True
                    for op in main_fn.block.operations:
                        op_name = getattr(op, "operator_name", "unknown")
                        if op_name == "const":
                            continue
                        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                        pref = getattr(usage, "preferred_compute_device", None)
                        dev_cls = type(pref).__name__.lower() if pref is not None else ""
                        if "neuralengine" in dev_cls:
                            placement_counts["ANE"] += 1
                            ane_resident_ops[op_name] = ane_resident_ops.get(op_name, 0) + 1
                        elif "gpu" in dev_cls:
                            placement_counts["GPU"] += 1
                        elif "cpu" in dev_cls:
                            placement_counts["CPU"] += 1
                            cpu_fallback_ops[op_name] = cpu_fallback_ops.get(op_name, 0) + 1
                        else:
                            placement_counts["UNKNOWN"] += 1
        except Exception:
            plan_supported = False

        non_unknown_ops = placement_counts["ANE"] + placement_counts["GPU"] + placement_counts["CPU"]
        ane_ratio = (
            round(100.0 * placement_counts["ANE"] / non_unknown_ops, 2)
            if non_unknown_ops > 0
            else None
        )
        sandbox_ane_blocked = bool(
            plan_supported
            and non_unknown_ops > 0
            and placement_counts["ANE"] == 0
            and placement_counts["GPU"] == 0
            and not torch.backends.mps.is_available()
        )

        return {
            "status": "SANDBOX_CPU_ONLY"
            if sandbox_ane_blocked
            else ("OK" if plan_supported else "EXPORTED_WITHOUT_COMPUTE_PLAN"),
            "compute_units": compute_units.upper(),
            "input_shapes": resolved_shapes,
            "mil_op_histogram": mil_op_histogram,
            "coreml_fp16_parity_rmse_vs_cpu_fp32": fp16_parity_rmse,
            "compute_plan_supported": plan_supported,
            "placement_counts": placement_counts if plan_supported else None,
            "ane_op_percentage": ane_ratio,
            "ane_resident_ops": ane_resident_ops,
            "cpu_fallback_ops": cpu_fallback_ops,
            "sandbox_note": (
                "Seatbelt sandbox blocked IOSurface / ANECompilerService (both GPU and ANE reported 0 ops). "
                "Run `apple-silicon-accel-mcp` in macOS user space to query true ANE hardware residency."
                if sandbox_ane_blocked
                else None
            ),
            "static_readiness": static_audit,
            "coexecution_recommendation": coexec_rec,
        }
