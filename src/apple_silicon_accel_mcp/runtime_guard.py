"""One-line PyTorch runtime hook (`guard_mps_runtime`) for catching dynamic MPS traps during forward().

Complements static AST scanning by intercepting real tensor dispatches inside `torch.nn.Module`
and `torch.nn.functional` calls—catching cross-file / third-party non-contiguous sliced conv/linear
weight strides (`MPS001`), `GroupNorm` + `channels_last` layout thrashing (`MPS002`), inner-forward
host-device sync stalls (`MPS004`: `.item()`, `.cpu()`, `.numpy()`, `bool(tensor)`, `nonzero`), and
runtime `float64` casts/allocations (`MPS005`) unconditionally across all PyTorch versions, while
version-gating pre-2.16 MPS traps (`MPS006`–`MPS010`) off when `(major, minor) >= (2, 16)`.
"""

from __future__ import annotations

import inspect
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .ast_auditor import (
    TORCH_2_16_GATE,
    _detect_torch_version,
    _parse_torch_version,
    inspect_array_or_tensor_strides,
)

__all__ = [
    "MpsRuntimeGuard",
    "MpsRuntimeTrapError",
    "RuntimeTrapFinding",
    "_parse_torch_version",
    "guard_mps_runtime",
]

_MPS_32BIT_INDEX_LIMIT: int = (1 << 31) - 1

_CONV_LINEAR_OP_NAMES: frozenset[str] = frozenset(
    {
        "conv1d",
        "conv2d",
        "conv3d",
        "conv_transpose1d",
        "conv_transpose2d",
        "conv_transpose3d",
        "linear",
    }
)

_SYNC_OP_NAMES: frozenset[str] = frozenset(
    {
        "item",
        "cpu",
        "numpy",
        "tolist",
        "__bool__",
        "__float__",
        "__int__",
        "nonzero",
    }
)

_NATIVE_METAL_2_16_RUNTIME_OPS: dict[str, str] = {
    "scaled_dot_product_attention": "Attention (~2.44x M5 Pro / ~2.07x M3 Ultra native Metal in PyTorch 2.16)",
    "multi_head_attention_forward": "Attention (~2.44x M5 Pro / ~2.07x M3 Ultra native Metal in PyTorch 2.16)",
    "fft_fft": "FFT c2c (~1.64x native Metal in PyTorch 2.16)",
    "fft_ifft": "IFFT c2c (~1.64x native Metal in PyTorch 2.16)",
    "fft_fft2": "2D FFT c2c (~1.64x native Metal in PyTorch 2.16)",
    "fft_ifft2": "2D IFFT c2c (~1.64x native Metal in PyTorch 2.16)",
    "fft_fftn": "N-D FFT c2c (~1.64x native Metal in PyTorch 2.16)",
    "fft_ifftn": "N-D IFFT c2c (~1.64x native Metal in PyTorch 2.16)",
    "fft": "FFT c2c (~1.64x native Metal in PyTorch 2.16)",
    "ifft": "IFFT c2c (~1.64x native Metal in PyTorch 2.16)",
    "fft2": "2D FFT c2c (~1.64x native Metal in PyTorch 2.16)",
    "ifft2": "2D IFFT c2c (~1.64x native Metal in PyTorch 2.16)",
    "fftn": "N-D FFT c2c (~1.64x native Metal in PyTorch 2.16)",
    "ifftn": "N-D IFFT c2c (~1.64x native Metal in PyTorch 2.16)",
    "fft_rfft": "FFT r2c (~2.27x native Metal in PyTorch 2.16)",
    "fft_irfft": "IFFT c2r (~2.27x native Metal in PyTorch 2.16)",
    "fft_rfft2": "2D FFT r2c (~2.27x native Metal in PyTorch 2.16)",
    "fft_irfft2": "2D IFFT c2r (~2.27x native Metal in PyTorch 2.16)",
    "fft_rfftn": "N-D FFT r2c (~2.27x native Metal in PyTorch 2.16)",
    "fft_irfftn": "N-D IFFT c2r (~2.27x native Metal in PyTorch 2.16)",
    "rfft": "FFT r2c (~2.27x native Metal in PyTorch 2.16)",
    "irfft": "IFFT c2r (~2.27x native Metal in PyTorch 2.16)",
    "rfft2": "2D FFT r2c (~2.27x native Metal in PyTorch 2.16)",
    "irfft2": "2D IFFT c2r (~2.27x native Metal in PyTorch 2.16)",
    "rfftn": "N-D FFT r2c (~2.27x native Metal in PyTorch 2.16)",
    "irfftn": "N-D IFFT c2r (~2.27x native Metal in PyTorch 2.16)",
    "lstm": "LSTM (native Metal kernel in PyTorch 2.16)",
}

_UPSAMPLE_2_16_RUNTIME_OPS: frozenset[str] = frozenset(
    {
        "interpolate",
        "upsample_nearest2d",
        "upsample_bilinear2d",
    }
)

_DETERMINISTIC_DIRECT_2_16_OPS: frozenset[str] = frozenset(
    {
        "scatter_reduce",
        "scatter_reduce_",
        "index_reduce",
        "index_reduce_",
    }
)

_DETERMINISTIC_BACKWARD_2_16_OPS: frozenset[str] = frozenset(
    {
        "grid_sample",
        "interpolate",
        "upsample_nearest2d",
        "upsample_bilinear2d",
        "max_pool2d",
        "max_pool2d_with_indices",
        "avg_pool2d",
        "adaptive_avg_pool2d",
    }
)

_LARGE_REDUCTION_2_16_RUNTIME_OPS: frozenset[str] = frozenset(
    {
        "norm",
        "linalg_vector_norm",
        "vector_norm",
        "linalg_norm",
        "linalg_matrix_norm",
        "matrix_norm",
        "std",
        "var",
        "linalg_cross",
        "cross",
    }
)

_INTERNAL_PATH_MARKERS: tuple[str, ...] = (
    "apple_silicon_accel_mcp/runtime_guard.py",
    "torch/overrides.py",
    "torch/nn/modules/module.py",
    "torch/_tensor.py",
)


def _is_runtime_unit_stride(stride_val: Any) -> bool:
    if isinstance(stride_val, int) and not isinstance(stride_val, bool):
        return stride_val == 1
    if isinstance(stride_val, (tuple, list)) and len(stride_val) > 0:
        return all(isinstance(v, int) and not isinstance(v, bool) and v == 1 for v in stride_val)
    return False


class MpsRuntimeTrapError(RuntimeError):
    """Raised when `guard_mps_runtime` intercepts a fail-closed MPS runtime hazard."""

    def __init__(self, finding: RuntimeTrapFinding) -> None:
        self.finding = finding
        loc = f"{finding.file}:{finding.line}"
        mod = f" [module={finding.module_path}]" if finding.module_path else ""
        super().__init__(
            f"[{finding.rule_id} {finding.severity}]{mod} at {loc}: {finding.title} — "
            f"{finding.explanation} Fix: {finding.deterministic_fix}"
        )


@dataclass(frozen=True)
class RuntimeTrapFinding:
    """Single dynamic hazard captured during a real PyTorch forward pass."""

    rule_id: str
    severity: str  # CRITICAL, HIGH, MEDIUM, LOW
    op_name: str
    module_path: str
    file: str
    line: int
    title: str
    explanation: str
    deterministic_fix: str
    auto_fixed: bool = False
    tensor_shape: tuple[int, ...] | None = None
    actual_strides: tuple[int, ...] | None = None
    expected_strides: tuple[int, ...] | None = None
    fixed_in_torch: str | None = None
    native_metal_in_torch: str | None = None


def _resolve_caller_location() -> tuple[str, int]:
    """Walk Python stack frames to locate the user or third-party model call site."""
    frame = inspect.currentframe()
    try:
        cur = frame.f_back if frame is not None else None
        while cur is not None:
            filename = cur.f_code.co_filename.replace("\\", "/")
            if not any(filename.endswith(m) or f"/{m}" in filename for m in _INTERNAL_PATH_MARKERS):
                # Prefer non-torch frames if available, otherwise return first non-guard frame
                if "/torch/nn/functional.py" not in filename:
                    try:
                        short = Path(filename).name if filename.startswith("<") else filename
                    except Exception:
                        short = filename
                    return (short, int(cur.f_lineno))
            cur = cur.f_back
    finally:
        del frame
    return ("<unknown>", 0)


class MpsRuntimeGuard:
    """Context manager & runtime hook inspector for PyTorch models and functional blocks.

    Usage:
        ```python
        from apple_silicon_accel_mcp import guard_mps_runtime

        with guard_mps_runtime(model) as guard:
            out = model(x)
        print(guard.summary())
        ```
    """

    def __init__(
        self,
        model: Any | None = None,
        *,
        fail_closed: bool = True,
        strict: bool = False,
        auto_fix_contiguous: bool = False,
        only_inside_module_forward: bool | None = None,
        torch_version: str | None = None,
    ) -> None:
        """Initialize the runtime guard.

        Args:
            model: Optional `torch.nn.Module` to attach submodule tracking hooks to. When omitted,
                all PyTorch ops inside the `with` block are still intercepted via `TorchFunctionMode`.
            fail_closed: If True (default) and `auto_fix_contiguous=False`, immediately raises
                `MpsRuntimeTrapError` on `CRITICAL` silent numerical corruption (`MPS001`).
            strict: If True, also raises `MpsRuntimeTrapError` immediately on `HIGH` performance
                and compatibility traps (`MPS002` GroupNorm+channels_last, `MPS004` sync, `MPS005` float64,
                and pre-2.16 `MPS008` / `MPS010`).
            auto_fix_contiguous: If True, automatically calls `.contiguous()` on sliced/strided
                `Conv` and `Linear` weight views on the fly (`MPS001` hot-healing) instead of raising.
            only_inside_module_forward: When `model` is provided, defaults to `True` for `MPS004`
                sync checks so `.cpu()` / `.item()` called *outside* `model.forward()` inside the
                same `with` block do not trigger false alarms.
            torch_version: Optional version override string (e.g. `"2.7.1"` or `"2.16.0rc1"`).
                When omitted, dynamically parses `torch.__version__` on context entry.
        """
        self.model = model
        self.fail_closed = fail_closed
        self.strict = strict
        self.auto_fix_contiguous = auto_fix_contiguous
        self.only_inside_module_forward = (
            (model is not None)
            if only_inside_module_forward is None
            else bool(only_inside_module_forward)
        )
        self._torch_version_override = torch_version
        self.detected_torch_version: str | None = None
        self.parsed_torch_version: tuple[int, int] = (0, 0)

        self.findings: list[RuntimeTrapFinding] = []
        self.ops_inspected: int = 0
        self.auto_fixes_applied: int = 0

        self._dedup_keys: set[tuple[Any, ...]] = set()
        self._module_stack: list[str] = []
        self._hook_handles: list[Any] = []
        self._mode: Any | None = None
        self._in_guard: bool = False

    @property
    def current_module_path(self) -> str:
        return self._module_stack[-1] if self._module_stack else ""

    def _record(self, finding: RuntimeTrapFinding) -> None:
        dedup_key = (
            finding.rule_id,
            finding.op_name,
            finding.module_path,
            finding.file,
            finding.line,
            finding.tensor_shape,
            finding.actual_strides,
        )
        if dedup_key not in self._dedup_keys:
            self._dedup_keys.add(dedup_key)
            self.findings.append(finding)

        if finding.auto_fixed:
            return
        if self.strict and finding.severity in {"CRITICAL", "HIGH"}:
            raise MpsRuntimeTrapError(finding)
        if self.fail_closed and finding.severity == "CRITICAL":
            raise MpsRuntimeTrapError(finding)

    def __enter__(self) -> MpsRuntimeGuard:
        try:
            import torch  # type: ignore[import-not-found]
            from torch.overrides import TorchFunctionMode  # type: ignore[import-not-found]
        except Exception as exc:  # pragma: no cover - guarded when torch is absent
            raise RuntimeError(
                "PyTorch (`torch>=2.2.0`) is required to use `guard_mps_runtime`."
            ) from exc

        raw_ver, parsed_ver = _detect_torch_version(self._torch_version_override)
        self.detected_torch_version = raw_ver
        self.parsed_torch_version = parsed_ver
        is_pre_2_16 = parsed_ver < TORCH_2_16_GATE

        if self.model is not None:
            if not isinstance(self.model, torch.nn.Module):
                raise TypeError(
                    f"`model` passed to guard_mps_runtime must be a torch.nn.Module or None, "
                    f"got {type(self.model)!r}"
                )
            for name, submod in self.model.named_modules():
                label = name or self.model.__class__.__name__

                def _make_pre(mod_label: str):
                    def _pre(_m: Any, _inp: Any) -> None:
                        self._module_stack.append(mod_label)

                    return _pre

                def _post(_m: Any, _inp: Any, _out: Any) -> None:
                    if self._module_stack:
                        self._module_stack.pop()

                self._hook_handles.append(submod.register_forward_pre_hook(_make_pre(label)))
                self._hook_handles.append(submod.register_forward_hook(_post))

        guard_self = self

        class _GuardFunctionMode(TorchFunctionMode):
            def __torch_function__(
                self,
                func: Any,
                types: Any,
                args: tuple[Any, ...] = (),
                kwargs: dict[str, Any] | None = None,
            ) -> Any:
                kwargs = kwargs or {}
                if guard_self._in_guard:
                    return func(*args, **kwargs)

                guard_self._in_guard = True
                try:
                    guard_self.ops_inspected += 1
                    op_name = getattr(func, "__name__", str(func))
                    mod_path = guard_self.current_module_path
                    inside_fwd = (not guard_self.only_inside_module_forward) or bool(
                        guard_self._module_stack
                    )

                    # 1. MPS001 (Unconditional across all versions): Sliced / non-contiguous weight in conv* or linear
                    if op_name in _CONV_LINEAR_OP_NAMES:
                        w_idx = 1 if len(args) >= 2 else None
                        weight = args[1] if w_idx is not None else kwargs.get("weight")
                        if isinstance(weight, torch.Tensor) and weight.ndim >= 2:
                            stride_info = inspect_array_or_tensor_strides(weight)
                            if (
                                stride_info["has_outer_channel_stride_trap"]
                                or not stride_info["is_dense_contiguous"]
                            ):
                                file_loc, line_loc = _resolve_caller_location()
                                will_fix = guard_self.auto_fix_contiguous
                                excess = stride_info["outer_stride_excess_elements"]
                                trap_detail = (
                                    f"outer channel stride excess={excess} elements "
                                    f"(actual_strides={stride_info['actual_strides']} vs "
                                    f"expected_strides={stride_info['expected_strides']})"
                                    if stride_info["has_outer_channel_stride_trap"]
                                    else (
                                        f"non-dense strides={stride_info['actual_strides']} vs "
                                        f"expected_strides={stride_info['expected_strides']}"
                                    )
                                )
                                finding = RuntimeTrapFinding(
                                    rule_id="MPS001",
                                    severity="CRITICAL",
                                    op_name=op_name,
                                    module_path=mod_path,
                                    file=file_loc,
                                    line=line_loc,
                                    title=f"Runtime non-contiguous weight tensor dispatched to {op_name}",
                                    explanation=(
                                        f"Weight shape={stride_info['shape']} has {trap_detail}. "
                                        "On Apple Silicon PyTorch MPS, packed conv/linear paths can "
                                        "read phase-shifted weights across output channels 1..N-1 "
                                        "with zero warnings (silent O(1) numerical corruption)."
                                    ),
                                    deterministic_fix=(
                                        "Call `.contiguous()` on the sliced weight view before "
                                        f"`{op_name}`, or split the parameter at module `__init__`."
                                    ),
                                    auto_fixed=will_fix,
                                    tensor_shape=stride_info["shape"],
                                    actual_strides=stride_info["actual_strides"],
                                    expected_strides=stride_info["expected_strides"],
                                )
                                if will_fix:
                                    dense_w = weight.contiguous()
                                    if w_idx is not None:
                                        args = (args[0], dense_w, *args[2:])
                                    else:
                                        kwargs = {**kwargs, "weight": dense_w}
                                    guard_self.auto_fixes_applied += 1
                                guard_self._record(finding)

                    # 2. MPS002 (Unconditional across all versions): Runtime GroupNorm receiving channels_last 4D tensor
                    if op_name == "group_norm":
                        inp = args[0] if len(args) >= 1 else kwargs.get("input")
                        if (
                            isinstance(inp, torch.Tensor)
                            and inp.ndim == 4
                            and not inp.is_contiguous()
                            and inp.is_contiguous(memory_format=torch.channels_last)
                        ):
                            file_loc, line_loc = _resolve_caller_location()
                            guard_self._record(
                                RuntimeTrapFinding(
                                    rule_id="MPS002",
                                    severity="HIGH",
                                    op_name=op_name,
                                    module_path=mod_path,
                                    file=file_loc,
                                    line=line_loc,
                                    title="Runtime channels_last (NHWC) tensor passed to group_norm",
                                    explanation=(
                                        f"4D activation shape={tuple(inp.shape)} entered `group_norm` "
                                        "in `torch.channels_last` layout (strides="
                                        f"{tuple(inp.stride())}). PyTorch MPS GroupNorm forces hidden "
                                        "NHWC -> NCHW contiguous copies."
                                    ),
                                    deterministic_fix=(
                                        "Keep GroupNorm networks in contiguous NCHW on PyTorch MPS, "
                                        "or port to MLX `fast::group_norm` / Pure-4D Core ML ANE."
                                    ),
                                    tensor_shape=tuple(int(d) for d in inp.shape),
                                    actual_strides=tuple(int(s) for s in inp.stride()),
                                )
                            )

                    # 3. MPS004 (Unconditional across all versions): Implicit host-device sync inside forward pass
                    if inside_fwd and op_name in _SYNC_OP_NAMES:
                        file_loc, line_loc = _resolve_caller_location()
                        t0 = args[0] if args and isinstance(args[0], torch.Tensor) else None
                        guard_self._record(
                            RuntimeTrapFinding(
                                rule_id="MPS004",
                                severity="HIGH",
                                op_name=op_name,
                                module_path=mod_path,
                                file=file_loc,
                                line=line_loc,
                                title=f"Runtime host-device sync (`{op_name}`) inside forward pass",
                                explanation=(
                                    f"Operation `{op_name}` forces CPU-GPU command-buffer "
                                    "synchronization or dynamic host readback during forward execution, "
                                    "stalling Metal GPU pipelining and breaking Core ML ANE export."
                                ),
                                deterministic_fix=(
                                    "Replace Python scalar conditions (`if tensor:`, `.item()`) with "
                                    "`torch.where`, and defer `.cpu()` / `.numpy()` until outer loop exit."
                                ),
                                tensor_shape=tuple(int(d) for d in t0.shape) if t0 is not None else None,
                            )
                        )

                    # 4. MPS005 (Unconditional across all versions): Runtime float64 allocation, cast, or operand
                    if inside_fwd:
                        f64_tensor: Any | None = None
                        f64_reason = ""
                        if op_name == "double":
                            f64_tensor = args[0] if args and isinstance(args[0], torch.Tensor) else None
                            f64_reason = "explicit `.double()` cast"
                        elif kwargs.get("dtype") is torch.float64 or (
                            op_name == "to" and any(a is torch.float64 for a in args)
                        ):
                            f64_tensor = args[0] if args and isinstance(args[0], torch.Tensor) else None
                            f64_reason = "`dtype=torch.float64` allocation or `.to(torch.float64)` cast"
                        else:
                            for a in args:
                                if isinstance(a, torch.Tensor) and a.dtype is torch.float64:
                                    f64_tensor = a
                                    f64_reason = f"`torch.float64` tensor operand entering `{op_name}`"
                                    break

                        if f64_reason:
                            file_loc, line_loc = _resolve_caller_location()
                            guard_self._record(
                                RuntimeTrapFinding(
                                    rule_id="MPS005",
                                    severity="HIGH",
                                    op_name=op_name,
                                    module_path=mod_path,
                                    file=file_loc,
                                    line=line_loc,
                                    title=f"Runtime float64 (FP64) operation (`{op_name}`) incompatible with Metal/ANE",
                                    explanation=(
                                        f"Detected {f64_reason}. Apple Metal GPUs (MPS/MLX) and "
                                        "Core ML ANE do not natively execute FP64, causing runtime "
                                        "TypeError crashes on MPS or CPU fallbacks."
                                    ),
                                    deterministic_fix=(
                                        "Cast inputs and buffers to `torch.float32` (or `float16` with "
                                        "`float32` state accumulation) before running `forward`."
                                    ),
                                    tensor_shape=tuple(int(d) for d in f64_tensor.shape)
                                    if f64_tensor is not None
                                    else None,
                                )
                            )

                    # 5. PyTorch < 2.16 version-gated checks (suppressed when detected PyTorch >= 2.16)
                    if is_pre_2_16 and inside_fwd:
                        first_tensor = next(
                            (a for a in args if isinstance(a, torch.Tensor)),
                            None,
                        )
                        if first_tensor is None:
                            first_tensor = next(
                                (v for v in kwargs.values() if isinstance(v, torch.Tensor)),
                                None,
                            )
                        grad_active = bool(torch.is_grad_enabled()) and (
                            any(isinstance(a, torch.Tensor) and a.requires_grad for a in args)
                            or any(
                                isinstance(v, torch.Tensor) and v.requires_grad
                                for v in kwargs.values()
                            )
                        )

                        # 5a. MPS006: Native Metal kernel migrations in 2.16 (Attention, FFT, layer_norm bwd, LSTM)
                        metal_216_desc: str | None = _NATIVE_METAL_2_16_RUNTIME_OPS.get(op_name)
                        if metal_216_desc is None and op_name == "layer_norm" and grad_active:
                            metal_216_desc = "layer_norm backward (~3.45x native Metal in PyTorch 2.16)"
                        if metal_216_desc is not None:
                            file_loc, line_loc = _resolve_caller_location()
                            guard_self._record(
                                RuntimeTrapFinding(
                                    rule_id="MPS006",
                                    severity="LOW",
                                    op_name=op_name,
                                    module_path=mod_path,
                                    file=file_loc,
                                    line=line_loc,
                                    title=f"Pre-2.16 MPSGraph/fallback dispatch for `{op_name}`",
                                    explanation=(
                                        f"Running `{op_name}` on PyTorch {raw_ver or '<2.16'} incurs "
                                        f"legacy MPSGraph/fallback overhead. {metal_216_desc}."
                                    ),
                                    deterministic_fix=(
                                        "Upgrade to PyTorch >= 2.16 for native Metal MPS kernels, "
                                        "or offload to MLX `mx.compile` when pinned to PyTorch < 2.16."
                                    ),
                                    tensor_shape=tuple(int(d) for d in first_tensor.shape)
                                    if first_tensor is not None
                                    else None,
                                    native_metal_in_torch="2.16",
                                )
                            )

                        # 5b. MPS007: Pre-2.16 U-Net upsample forward layout regression (~5.6x slower vs 2.13)
                        if (
                            op_name in _UPSAMPLE_2_16_RUNTIME_OPS
                            and first_tensor is not None
                            and first_tensor.ndim == 4
                        ):
                            file_loc, line_loc = _resolve_caller_location()
                            guard_self._record(
                                RuntimeTrapFinding(
                                    rule_id="MPS007",
                                    severity="MEDIUM",
                                    op_name=op_name,
                                    module_path=mod_path,
                                    file=file_loc,
                                    line=line_loc,
                                    title=f"Pre-2.16 MPS U-Net upsample forward layout regression (`{op_name}`)",
                                    explanation=(
                                        f"4D spatial upsample `{op_name}` on shape="
                                        f"{tuple(int(d) for d in first_tensor.shape)} suffered up to "
                                        "~5.6x forward layout slowdown on MPS prior to PyTorch 2.16."
                                    ),
                                    deterministic_fix=(
                                        "Upgrade to PyTorch >= 2.16 (fixed_in_torch='2.16') or "
                                        "materialize contiguous NCHW tensors before upsampling on < 2.16."
                                    ),
                                    tensor_shape=tuple(int(d) for d in first_tensor.shape),
                                    actual_strides=tuple(int(s) for s in first_tensor.stride()),
                                    fixed_in_torch="2.16",
                                )
                            )

                        # 5c. MPS008: Pre-2.16 stride-1 max_pool2d silent NaN swallowing
                        if op_name in {"max_pool2d", "max_pool2d_with_indices"}:
                            k_size = args[1] if len(args) >= 2 else kwargs.get("kernel_size")
                            s_val = args[2] if len(args) >= 3 else kwargs.get("stride")
                            eff_stride = k_size if (s_val is None or s_val == () or s_val == []) else s_val
                            if _is_runtime_unit_stride(eff_stride):
                                file_loc, line_loc = _resolve_caller_location()
                                guard_self._record(
                                    RuntimeTrapFinding(
                                        rule_id="MPS008",
                                        severity="HIGH",
                                        op_name=op_name,
                                        module_path=mod_path,
                                        file=file_loc,
                                        line=line_loc,
                                        title=f"Pre-2.16 MPS stride-1 `{op_name}` silent NaN swallowing risk",
                                        explanation=(
                                            f"`{op_name}` with unit stride={eff_stride!r} on PyTorch "
                                            f"{raw_ver or '<2.16'} can silently swallow NaN values on MPS "
                                            "instead of propagating NaN."
                                        ),
                                        deterministic_fix=(
                                            "Upgrade to PyTorch >= 2.16 (fixed_in_torch='2.16') or "
                                            "guard inputs with explicit NaN checks on PyTorch < 2.16."
                                        ),
                                        tensor_shape=tuple(int(d) for d in first_tensor.shape)
                                        if first_tensor is not None
                                        else None,
                                        fixed_in_torch="2.16",
                                    )
                                )

                        # 5d. MPS009: Pre-2.16 deterministic MPS algorithm gaps
                        det_fn = getattr(torch, "are_deterministic_algorithms_enabled", None)
                        det_enabled = bool(det_fn()) if callable(det_fn) else False
                        if det_enabled and (
                            op_name in _DETERMINISTIC_DIRECT_2_16_OPS
                            or (op_name in _DETERMINISTIC_BACKWARD_2_16_OPS and grad_active)
                        ):
                            file_loc, line_loc = _resolve_caller_location()
                            guard_self._record(
                                RuntimeTrapFinding(
                                    rule_id="MPS009",
                                    severity="MEDIUM",
                                    op_name=op_name,
                                    module_path=mod_path,
                                    file=file_loc,
                                    line=line_loc,
                                    title=(
                                        f"Pre-2.16 MPS deterministic gap for `{op_name}` under "
                                        "`use_deterministic_algorithms(True)`"
                                    ),
                                    explanation=(
                                        f"On PyTorch {raw_ver or '<2.16'}, `{op_name}` lacks full "
                                        "deterministic MPS kernel coverage when deterministic algorithms "
                                        "are enabled. PyTorch 2.16 added deterministic MPS implementations "
                                        "for scatter_reduce, index_reduce, and grid_sample/interpolate/pooling backward."
                                    ),
                                    deterministic_fix=(
                                        "Upgrade to PyTorch >= 2.16 (fixed_in_torch='2.16') or use "
                                        "`torch.use_deterministic_algorithms(True, warn_only=True)` on < 2.16."
                                    ),
                                    tensor_shape=tuple(int(d) for d in first_tensor.shape)
                                    if first_tensor is not None
                                    else None,
                                    fixed_in_torch="2.16",
                                )
                            )

                        # 5e. MPS010: Pre-2.16 32-bit reduction indexing overflow on > 2^31 - 1 elements
                        if (
                            op_name in _LARGE_REDUCTION_2_16_RUNTIME_OPS
                            and first_tensor is not None
                            and int(first_tensor.numel()) > _MPS_32BIT_INDEX_LIMIT
                        ):
                            file_loc, line_loc = _resolve_caller_location()
                            guard_self._record(
                                RuntimeTrapFinding(
                                    rule_id="MPS010",
                                    severity="HIGH",
                                    op_name=op_name,
                                    module_path=mod_path,
                                    file=file_loc,
                                    line=line_loc,
                                    title=f"Pre-2.16 MPS 32-bit reduction index overflow in `{op_name}`",
                                    explanation=(
                                        f"Tensor shape={tuple(int(d) for d in first_tensor.shape)} "
                                        f"(numel={int(first_tensor.numel())} > {_MPS_32BIT_INDEX_LIMIT}) "
                                        f"entered `{op_name}` on PyTorch {raw_ver or '<2.16'}, risking "
                                        "32-bit index truncation on MPS. 64-bit reduction indexing was "
                                        "restored in PyTorch 2.16."
                                    ),
                                    deterministic_fix=(
                                        "Upgrade to PyTorch >= 2.16 (fixed_in_torch='2.16') or "
                                        "chunk outer dimensions below 2^31 - 1 elements on < 2.16."
                                    ),
                                    tensor_shape=tuple(int(d) for d in first_tensor.shape),
                                    fixed_in_torch="2.16",
                                )
                            )
                finally:
                    guard_self._in_guard = False

                return func(*args, **kwargs)

        self._mode = _GuardFunctionMode()
        self._mode.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            if self._mode is not None:
                self._mode.__exit__(exc_type, exc_val, exc_tb)
        finally:
            self._mode = None
            for handle in self._hook_handles:
                try:
                    handle.remove()
                except Exception:
                    pass
            self._hook_handles.clear()
            self._module_stack.clear()

    def summary(self) -> dict[str, Any]:
        """Return a structured, JSON-serializable runtime audit report."""
        counts_by_severity = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
        counts_by_rule: dict[str, int] = {}
        unfixed_critical = 0
        for f in self.findings:
            counts_by_severity[f.severity] = counts_by_severity.get(f.severity, 0) + 1
            counts_by_rule[f.rule_id] = counts_by_rule.get(f.rule_id, 0) + 1
            if f.severity == "CRITICAL" and not f.auto_fixed:
                unfixed_critical += 1

        if unfixed_critical > 0:
            status = "FAIL"
        elif self.auto_fixes_applied > 0 and len(self.findings) == self.auto_fixes_applied:
            status = "HEALED"
        elif self.findings:
            status = "PASS_WITH_WARNINGS"
        else:
            status = "CLEAN"

        return {
            "status": status,
            "ops_inspected": self.ops_inspected,
            "total_findings": len(self.findings),
            "auto_fixes_applied": self.auto_fixes_applied,
            "counts_by_severity": counts_by_severity,
            "counts_by_rule": counts_by_rule,
            "findings": [asdict(f) for f in self.findings],
        }


def guard_mps_runtime(
    model: Any | None = None,
    *,
    fail_closed: bool = True,
    strict: bool = False,
    auto_fix_contiguous: bool = False,
    only_inside_module_forward: bool | None = None,
    torch_version: str | None = None,
) -> MpsRuntimeGuard:
    """One-line context manager intercepting dynamic PyTorch MPS/Metal/ANE traps during `forward()`.

    Examples:
        Fail-closed guard on any third-party model (raises `MpsRuntimeTrapError` on `MPS001`):
        >>> with guard_mps_runtime(model) as guard:
        ...     out = model(x)

        Hot-heal sliced non-contiguous conv/linear weights in third-party packages on the fly:
        >>> with guard_mps_runtime(model, auto_fix_contiguous=True) as guard:
        ...     out = model(x)

        Audit-only mode collecting runtime traps with automatic PyTorch 2.16 version gating:
        >>> with guard_mps_runtime(model, fail_closed=False) as guard:
        ...     out = model(x)
        >>> report = guard.summary()
    """
    return MpsRuntimeGuard(
        model=model,
        fail_closed=fail_closed,
        strict=strict,
        auto_fix_contiguous=auto_fix_contiguous,
        only_inside_module_forward=only_inside_module_forward,
        torch_version=torch_version,
    )
