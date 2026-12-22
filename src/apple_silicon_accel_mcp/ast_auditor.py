"""Static AST and dynamic tensor-stride auditor for PyTorch MPS, Metal, and ANE traps."""

from __future__ import annotations

import ast
import inspect
import math
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .hardware import compute_slc_micro_batch

TORCH_2_16_GATE: tuple[int, int] = (2, 16)


def _parse_torch_version(version: str | None) -> tuple[int, int]:
    """Safely parse a PyTorch version string (including dev/rc/alpha/+local suffixes) into ``(major, minor)``.

    Returns ``(0, 0)`` when ``version`` is missing or unparseable so version-gated checks
    fail closed (treating unknown versions as ``< (2, 16)``).
    """
    if not version or not isinstance(version, str):
        return (0, 0)
    match = re.match(r"^\s*(\d+)\.(\d+)", version)
    if not match:
        return (0, 0)
    return (int(match.group(1)), int(match.group(2)))


def _detect_torch_version(torch_version: str | None = None) -> tuple[str | None, tuple[int, int]]:
    """Resolve ``(raw_version_str, (major, minor))`` from explicit override or active ``torch.__version__``."""
    if torch_version is not None:
        return (torch_version, _parse_torch_version(torch_version))
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        try:
            import torch as torch_mod  # type: ignore[import-not-found]
        except Exception:
            return (None, (0, 0))
    raw = getattr(torch_mod, "__version__", None)
    raw_str = str(raw) if raw is not None else None
    return (raw_str, _parse_torch_version(raw_str))


@dataclass(frozen=True)
class MpsRuleSpec:
    """Declarative metadata entry in the PyTorch MPS / Metal / ANE trap rule catalog."""

    rule_id: str
    severity: str
    title: str
    unconditional: bool = True
    fixed_in_torch: str | None = None
    native_metal_in_torch: str | None = None
    summary: str = ""


MPS_RULE_CATALOG: dict[str, MpsRuleSpec] = {
    "MPS001": MpsRuleSpec(
        rule_id="MPS001",
        severity="CRITICAL",
        title="Non-contiguous sliced Conv/Linear weight outer-stride corruption",
        unconditional=True,
        summary="Active across all PyTorch versions (including 2.16+); requires .contiguous() or auto_fix_contiguous=True.",
    ),
    "MPS002": MpsRuleSpec(
        rule_id="MPS002",
        severity="HIGH",
        title="GroupNorm + torch.channels_last layout thrashing",
        unconditional=True,
        summary="Active across all PyTorch versions; MPS GroupNorm forces hidden NHWC <-> NCHW copies.",
    ),
    "MPS003": MpsRuleSpec(
        rule_id="MPS003",
        severity="MEDIUM",
        title='Eager torch.autocast("mps", dtype=torch.bfloat16) cast ping-pong overhead',
        unconditional=True,
        summary="Active across all PyTorch versions on small/medium spatial models.",
    ),
    "MPS004": MpsRuleSpec(
        rule_id="MPS004",
        severity="HIGH",
        title="Host-device synchronization stall inside loop or forward pass",
        unconditional=True,
        summary="Active across all PyTorch versions (.item(), .cpu(), .numpy(), bool(tensor), nonzero).",
    ),
    "MPS005": MpsRuleSpec(
        rule_id="MPS005",
        severity="HIGH",
        title="Explicit float64 (FP64) incompatible with Metal / MPS / ANE",
        unconditional=True,
        summary="Active across all PyTorch versions; Apple Metal GPUs and ANE have no native FP64.",
    ),
    "MPS006": MpsRuleSpec(
        rule_id="MPS006",
        severity="LOW",
        title="Pre-2.16 MPSGraph/fallback overhead on Attention, FFT, layer_norm backward, and LSTM",
        unconditional=False,
        native_metal_in_torch="2.16",
        summary=(
            "Migrated to native Metal kernels in PyTorch 2.16 (Attention ~2.44x M5 Pro / ~2.07x M3 Ultra, "
            "FFT r2c ~2.27x / c2c ~1.64x, layer_norm backward ~3.45x, LSTM); no off-MPS warning in 2.16+."
        ),
    ),
    "MPS007": MpsRuleSpec(
        rule_id="MPS007",
        severity="MEDIUM",
        title="Pre-2.16 U-Net upsample forward layout regression (~5.6x slowdown vs 2.13)",
        unconditional=False,
        fixed_in_torch="2.16",
        summary="U-Net F.interpolate / nn.Upsample forward layout regression resolved in PyTorch 2.16.",
    ),
    "MPS008": MpsRuleSpec(
        rule_id="MPS008",
        severity="HIGH",
        title="Pre-2.16 stride-1 max_pool2d silent NaN swallowing on MPS",
        unconditional=False,
        fixed_in_torch="2.16",
        summary="Stride-1 max_pool2d propagates NaN properly in PyTorch 2.16+; risk alert gated to < 2.16.",
    ),
    "MPS009": MpsRuleSpec(
        rule_id="MPS009",
        severity="MEDIUM",
        title="Pre-2.16 incomplete MPS coverage under torch.use_deterministic_algorithms(True)",
        unconditional=False,
        fixed_in_torch="2.16",
        summary=(
            "PyTorch 2.16 covers MPS deterministic scatter_reduce, index_reduce, and "
            "grid_sample / interpolate / pooling backward."
        ),
    ),
    "MPS010": MpsRuleSpec(
        rule_id="MPS010",
        severity="MEDIUM",
        title="Pre-2.16 32-bit reduction indexing truncation on large MPS tensors",
        unconditional=False,
        fixed_in_torch="2.16",
        summary="64-bit reduction indexing restored in PyTorch 2.16 for norm/std/var and linalg.cross.",
    ),
    "SIMD001": MpsRuleSpec(
        rule_id="SIMD001",
        severity="LOW",
        title="Unaligned Conv2d/Linear hidden width vs 32-channel Metal SIMD tile",
        unconditional=True,
        summary="Active across all PyTorch versions for 8x8 simdgroup_matrix and cache-line alignment.",
    ),
    "ANE001": MpsRuleSpec(
        rule_id="ANE001",
        severity="INFO",
        title="nn.Linear inside Conv2d spatial module (Core ML ANE 1x1 Conv2d offload candidate)",
        unconditional=True,
        summary="Active across all PyTorch versions when targeting Core ML 16-Core ANE.",
    ),
}


@dataclass(frozen=True)
class AuditFinding:
    """Single deterministic trap finding in user PyTorch/scientific Python code."""

    rule_id: str
    severity: str  # CRITICAL, HIGH, MEDIUM, LOW, INFO
    file: str
    line: int
    col: int
    snippet: str
    title: str
    explanation: str
    deterministic_fix: str
    fixed_in_torch: str | None = None
    native_metal_in_torch: str | None = None


_CONV_LINEAR_FUNCS: set[str] = {
    "conv1d",
    "conv2d",
    "conv3d",
    "conv_transpose1d",
    "conv_transpose2d",
    "conv_transpose3d",
    "linear",
}

_VIEW_PRODUCING_METHODS: set[str] = {
    "narrow",
    "select",
    "transpose",
    "permute",
    "unfold",
}

_SYNC_METHODS: set[str] = {
    "item",
    "cpu",
    "numpy",
}

_NATIVE_METAL_2_16_OPS: dict[str, str] = {
    "scaled_dot_product_attention": "Attention (~2.44x on M5 Pro, ~2.07x on M3 Ultra in PyTorch 2.16)",
    "MultiheadAttention": "MultiheadAttention (~2.44x on M5 Pro, ~2.07x on M3 Ultra in PyTorch 2.16)",
    "multi_head_attention_forward": "Attention (~2.44x on M5 Pro, ~2.07x on M3 Ultra in PyTorch 2.16)",
    "fft": "FFT c2c (~1.64x native Metal kernel in PyTorch 2.16)",
    "ifft": "FFT c2c (~1.64x native Metal kernel in PyTorch 2.16)",
    "fft2": "2D FFT c2c (~1.64x native Metal kernel in PyTorch 2.16)",
    "ifft2": "2D IFFT c2c (~1.64x native Metal kernel in PyTorch 2.16)",
    "fftn": "N-D FFT c2c (~1.64x native Metal kernel in PyTorch 2.16)",
    "ifftn": "N-D IFFT c2c (~1.64x native Metal kernel in PyTorch 2.16)",
    "rfft": "FFT r2c (~2.27x native Metal kernel in PyTorch 2.16)",
    "irfft": "IFFT c2r (~2.27x native Metal kernel in PyTorch 2.16)",
    "rfft2": "2D FFT r2c (~2.27x native Metal kernel in PyTorch 2.16)",
    "irfft2": "2D IFFT c2r (~2.27x native Metal kernel in PyTorch 2.16)",
    "rfftn": "N-D FFT r2c (~2.27x native Metal kernel in PyTorch 2.16)",
    "irfftn": "N-D IFFT c2r (~2.27x native Metal kernel in PyTorch 2.16)",
    "LayerNorm": "LayerNorm backward (~3.45x native Metal kernel in PyTorch 2.16)",
    "layer_norm": "layer_norm backward (~3.45x native Metal kernel in PyTorch 2.16)",
    "LSTM": "LSTM (native Metal kernel in PyTorch 2.16)",
    "lstm": "lstm (native Metal kernel in PyTorch 2.16)",
}

_UPSAMPLE_2_16_OPS: set[str] = {
    "interpolate",
    "Upsample",
    "UpsamplingNearest2d",
    "UpsamplingBilinear2d",
}

_DETERMINISTIC_2_16_GAP_OPS: set[str] = {
    "scatter_reduce",
    "scatter_reduce_",
    "index_reduce",
    "index_reduce_",
    "grid_sample",
    "interpolate",
    "max_pool2d",
    "avg_pool2d",
    "adaptive_avg_pool2d",
    "MaxPool2d",
    "AvgPool2d",
    "AdaptiveAvgPool2d",
}

_LARGE_REDUCTION_2_16_OPS: set[str] = {
    "norm",
    "vector_norm",
    "matrix_norm",
    "std",
    "var",
    "cross",
}

_SKIP_DIRS: set[str] = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "build",
    "dist",
    ".pytest_cache",
    ".mypy_cache",
}


def check_weight_stride_geometry(
    shape: tuple[int, ...],
    item_strides: tuple[int, ...],
) -> dict[str, Any]:
    """Verify whether a Conv/Linear weight tensor has dense C-contiguous strides.

    PyTorch MPS conv/linear kernels can silently misread weights when a parameter is sliced
    along an inner axis (e.g., ``weight[:, 1:, :, :]``), leaving ``item_strides[0]`` equal
    to the unsliced outer stride instead of ``prod(shape[1:])``.
    """
    if len(shape) != len(item_strides):
        raise ValueError(f"shape rank {len(shape)} != stride rank {len(item_strides)}")
    if len(shape) < 2:
        return {
            "is_dense_contiguous": True,
            "has_outer_channel_stride_trap": False,
            "expected_strides": tuple(item_strides),
            "actual_strides": tuple(item_strides),
            "outer_stride_excess_elements": 0,
        }

    expected: list[int] = [1] * len(shape)
    running = 1
    for idx in range(len(shape) - 1, -1, -1):
        expected[idx] = running
        running *= max(1, int(shape[idx]))
    expected_tuple = tuple(expected)
    actual_tuple = tuple(int(s) for s in item_strides)

    # Zero-sized or singleton outer dimension cannot corrupt subsequent output channels
    is_dense = all(
        (dim <= 1) or (act == exp)
        for dim, act, exp in zip(shape, actual_tuple, expected_tuple)
    )
    inner_contiguous = all(
        (dim <= 1) or (act == exp)
        for dim, act, exp in zip(shape[1:], actual_tuple[1:], expected_tuple[1:])
    )
    outer_mismatch = (shape[0] > 1) and (actual_tuple[0] != expected_tuple[0])
    outer_trap = bool(outer_mismatch and inner_contiguous)

    return {
        "is_dense_contiguous": is_dense,
        "has_outer_channel_stride_trap": outer_trap,
        "expected_strides": expected_tuple,
        "actual_strides": actual_tuple,
        "outer_stride_excess_elements": int(actual_tuple[0] - expected_tuple[0])
        if outer_mismatch
        else 0,
    }


def inspect_array_or_tensor_strides(weight: Any) -> dict[str, Any]:
    """Inspect a NumPy ndarray or PyTorch Tensor for the MPS sliced-weight stride trap."""
    if hasattr(weight, "stride") and callable(weight.stride) and hasattr(weight, "shape"):
        shape = tuple(int(d) for d in weight.shape)
        item_strides = tuple(int(s) for s in weight.stride())
    elif hasattr(weight, "strides") and hasattr(weight, "itemsize") and hasattr(weight, "shape"):
        shape = tuple(int(d) for d in weight.shape)
        itemsize = int(weight.itemsize)
        item_strides = tuple(int(b // itemsize) for b in weight.strides)
    else:
        raise TypeError(f"Unsupported weight type for stride inspection: {type(weight)!r}")

    report = check_weight_stride_geometry(shape=shape, item_strides=item_strides)
    report["shape"] = shape
    return report


def _is_contiguous_wrapped(node: ast.AST) -> bool:
    """Return True if expression ends in `.contiguous()` or `np.ascontiguousarray(...)`."""
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "contiguous":
            return True
        if isinstance(node.func, ast.Attribute) and node.func.attr == "ascontiguousarray":
            return True
        if isinstance(node.func, ast.Name) and node.func.id == "ascontiguousarray":
            return True
    return False


def _is_non_contiguous_slice_or_view(node: ast.AST) -> bool:
    """Return True if AST expression creates a potentially strided tensor slice/view."""
    if _is_contiguous_wrapped(node):
        return False

    if isinstance(node, ast.Subscript):
        slc = node.slice
        if isinstance(slc, ast.Slice):
            return True
        if isinstance(slc, ast.Tuple):
            return any(isinstance(elt, ast.Slice) for elt in slc.elts)
        return False

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in _VIEW_PRODUCING_METHODS:
            return True
        if node.func.attr in {"to", "half", "float", "bfloat16"}:
            return _is_non_contiguous_slice_or_view(node.func.value)

    return False


def _call_func_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _is_unit_int_constant(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
        and node.value == 1
    )


def _is_unit_stride_ast(node: ast.AST | None) -> bool:
    if node is None:
        return False
    if _is_unit_int_constant(node):
        return True
    if isinstance(node, (ast.Tuple, ast.List)) and node.elts:
        return all(_is_unit_int_constant(elt) for elt in node.elts)
    return False


def _extract_max_pool2d_unit_stride(call: ast.Call, fname: str) -> bool:
    """Return True when `F.max_pool2d` or `nn.MaxPool2d` resolves to `stride=1` / `(1, 1)`."""
    kernel_idx = 1 if fname == "max_pool2d" else 0
    stride_idx = 2 if fname == "max_pool2d" else 1

    kernel_arg: ast.AST | None = call.args[kernel_idx] if len(call.args) > kernel_idx else None
    stride_arg: ast.AST | None = call.args[stride_idx] if len(call.args) > stride_idx else None
    for kw in call.keywords:
        if kw.arg == "kernel_size":
            kernel_arg = kw.value
        elif kw.arg == "stride":
            stride_arg = kw.value

    if stride_arg is None or (isinstance(stride_arg, ast.Constant) and stride_arg.value is None):
        stride_arg = kernel_arg
    return _is_unit_stride_ast(stride_arg)


class _PyTorchTrapVisitor(ast.NodeVisitor):
    """AST visitor scanning a Python file for MPS, Metal, and Core ML ANE traps."""

    def __init__(
        self,
        file_label: str,
        source_lines: list[str],
        torch_version_tuple: tuple[int, int] = (0, 0),
    ) -> None:
        self.file_label = file_label
        self.source_lines = source_lines
        self.torch_version_tuple = torch_version_tuple
        self._is_pre_2_16 = torch_version_tuple < TORCH_2_16_GATE
        self.findings: list[AuditFinding] = []
        self._loop_depth = 0
        self._non_contiguous_vars_stack: list[dict[str, int]] = [{}]
        self._has_group_norm: list[int] = []
        self._has_channels_last: list[int] = []
        self._class_has_conv2d: bool = False
        self._class_linear_nodes: list[ast.Call] = []
        self._deterministic_algo_calls: list[ast.Call] = []
        self._deterministic_gap_ops: list[tuple[str, int]] = []

    def _snippet(self, lineno: int) -> str:
        if 1 <= lineno <= len(self.source_lines):
            return self.source_lines[lineno - 1].strip()
        return ""

    def _add(
        self,
        rule_id: str,
        severity: str,
        node: ast.AST,
        title: str,
        explanation: str,
        deterministic_fix: str,
        *,
        fixed_in_torch: str | None = None,
        native_metal_in_torch: str | None = None,
    ) -> None:
        lineno = getattr(node, "lineno", 1)
        col = getattr(node, "col_offset", 0)
        spec = MPS_RULE_CATALOG.get(rule_id)
        self.findings.append(
            AuditFinding(
                rule_id=rule_id,
                severity=severity,
                file=self.file_label,
                line=lineno,
                col=col,
                snippet=self._snippet(lineno),
                title=title,
                explanation=explanation,
                deterministic_fix=deterministic_fix,
                fixed_in_torch=fixed_in_torch
                if fixed_in_torch is not None
                else (spec.fixed_in_torch if spec is not None else None),
                native_metal_in_torch=native_metal_in_torch
                if native_metal_in_torch is not None
                else (spec.native_metal_in_torch if spec is not None else None),
            )
        )

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        prev_conv = self._class_has_conv2d
        prev_lin = self._class_linear_nodes
        self._class_has_conv2d = False
        self._class_linear_nodes = []
        self.generic_visit(node)
        if self._class_has_conv2d and self._class_linear_nodes:
            for lin_call in self._class_linear_nodes:
                self._add(
                    rule_id="ANE001",
                    severity="INFO",
                    node=lin_call,
                    title="nn.Linear inside Conv2d spatial module (Core ML ANE offload candidate)",
                    explanation=(
                        f"Class '{node.name}' mixes Conv2d and nn.Linear. On Apple Neural Engine "
                        "(ANE), rank-2/3 Linear layers on spatial tokens or FiLM projections can "
                        "trigger GPU/CPU transitions when exported via coremltools."
                    ),
                    deterministic_fix=(
                        "Rewrite spatial/channel projections as nn.Conv2d(in_ch, out_ch, kernel_size=1) "
                        "operating on 4D BC1S / BCHW tensors when targeting Core ML ANE."
                    ),
                )
        self._class_has_conv2d = prev_conv
        self._class_linear_nodes = prev_lin

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._non_contiguous_vars_stack.append({})
        self.generic_visit(node)
        self._non_contiguous_vars_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._non_contiguous_vars_stack.append({})
        self.generic_visit(node)
        self._non_contiguous_vars_stack.pop()

    def visit_For(self, node: ast.For) -> None:
        self._loop_depth += 1
        self.generic_visit(node)
        self._loop_depth -= 1

    def visit_While(self, node: ast.While) -> None:
        self._loop_depth += 1
        self.generic_visit(node)
        self._loop_depth -= 1

    def visit_Assign(self, node: ast.Assign) -> None:
        scope = self._non_contiguous_vars_stack[-1]
        is_sliced = _is_non_contiguous_slice_or_view(node.value)
        is_contig = _is_contiguous_wrapped(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                if is_sliced:
                    scope[target.id] = node.lineno
                elif is_contig or target.id in scope:
                    scope.pop(target.id, None)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        scope = self._non_contiguous_vars_stack[-1]
        if node.value is not None and isinstance(node.target, ast.Name):
            if _is_non_contiguous_slice_or_view(node.value):
                scope[node.target.id] = node.lineno
            else:
                scope.pop(node.target.id, None)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == "channels_last":
            self._has_channels_last.append(node.lineno)
        if node.attr in {"float64", "double"} and isinstance(node.value, ast.Name):
            if node.value.id in {"torch", "np", "numpy", "mx"}:
                self._add(
                    rule_id="MPS005",
                    severity="HIGH",
                    node=node,
                    title=f"Explicit {node.value.id}.{node.attr} incompatible with Metal / MPS / ANE",
                    explanation=(
                        "Apple Metal GPUs, PyTorch MPS, MLX Metal kernels, and Core ML ANE do not "
                        "natively execute float64 (FP64), causing hard RuntimeErrors or silent CPU fallback."
                    ),
                    deterministic_fix="Cast boundary data to float32 before transferring tensors to MPS/MLX/CoreML.",
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        fname = _call_func_name(node)

        if fname in _CONV_LINEAR_FUNCS:
            weight_arg: ast.AST | None = None
            if len(node.args) >= 2:
                weight_arg = node.args[1]
            for kw in node.keywords:
                if kw.arg == "weight":
                    weight_arg = kw.value
                    break

            if weight_arg is not None:
                scope = self._non_contiguous_vars_stack[-1]
                direct_slice = _is_non_contiguous_slice_or_view(weight_arg)
                aliased_line = (
                    scope.get(weight_arg.id)
                    if isinstance(weight_arg, ast.Name)
                    else None
                )
                if direct_slice or aliased_line is not None:
                    origin_note = (
                        f" (sliced view assigned on line {aliased_line})"
                        if aliased_line is not None
                        else ""
                    )
                    self._add(
                        rule_id="MPS001",
                        severity="CRITICAL",
                        node=node,
                        title=f"Non-contiguous sliced weight view passed to {fname} on MPS",
                        explanation=(
                            f"Passing a sliced or narrowed weight view{origin_note} directly to "
                            f"'{fname}' leaves outer channel stride > dense kernel volume. PyTorch MPS "
                            "convolution/linear dispatch can read phase-shifted weights with zero "
                            "warnings, causing silent O(1) numerical corruption."
                        ),
                        deterministic_fix=(
                            "Materialize a dense layout via `.contiguous()` on the sliced weight "
                            "(e.g., `weight[:, 1:].contiguous()`), or split static/dynamic stems "
                            "into separate modules at initialization."
                        ),
                    )

        if fname in {"GroupNorm", "group_norm"}:
            self._has_group_norm.append(node.lineno)

        if fname == "Conv2d":
            self._class_has_conv2d = True
            self._check_simd_alignment(node, op_name="Conv2d", arg_indices=(0, 1))

        if fname == "Linear":
            self._class_linear_nodes.append(node)
            self._check_simd_alignment(node, op_name="Linear", arg_indices=(0, 1))

        if fname == "autocast":
            is_mps = False
            is_bf16 = False
            for arg in node.args:
                if isinstance(arg, ast.Constant) and arg.value == "mps":
                    is_mps = True
            for kw in node.keywords:
                if (
                    kw.arg == "device_type"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value == "mps"
                ):
                    is_mps = True
                if kw.arg == "dtype" and isinstance(kw.value, ast.Attribute):
                    if kw.value.attr == "bfloat16":
                        is_bf16 = True
            if is_mps and is_bf16:
                self._add(
                    rule_id="MPS003",
                    severity="MEDIUM",
                    node=node,
                    title='Eager torch.autocast("mps", dtype=torch.bfloat16) cast ping-pong',
                    explanation=(
                        "Eager MPS bfloat16 autocast promotes normalizations and reductions back "
                        "to float32, inserting dozens of per-op fp32 <-> bf16 cast kernels that "
                        "often run slower than pure fp32 or explicit fp16 on sub-50M models."
                    ),
                    deterministic_fix=(
                        "Benchmark explicit fp16 weights (with fp32 integrator accumulation) or "
                        "compiled MLX bf16/fp16 via `benchmark_roofline` instead of eager MPS autocast."
                    ),
                )

        if self._loop_depth > 0 and isinstance(node.func, ast.Attribute):
            if node.func.attr in _SYNC_METHODS:
                self._add(
                    rule_id="MPS004",
                    severity="HIGH",
                    node=node,
                    title=f"Host-device synchronization `.{node.func.attr}()` inside loop",
                    explanation=(
                        f"Calling `.{node.func.attr}()` inside an active loop flushes the Metal "
                        "command queue and stalls CPU-GPU pipelining on every iteration."
                    ),
                    deterministic_fix=(
                        "Accumulate metrics as device tensors across iterations and transfer/read "
                        "once at outer logging or checkpoint boundaries."
                    ),
                )

        # PyTorch < 2.16 version-gated checks (suppressed when detected PyTorch >= 2.16)
        if self._is_pre_2_16 and fname is not None:
            if fname in _NATIVE_METAL_2_16_OPS:
                gain_desc = _NATIVE_METAL_2_16_OPS[fname]
                self._add(
                    rule_id="MPS006",
                    severity="LOW",
                    node=node,
                    title=f"Pre-2.16 MPSGraph/fallback dispatch for `{fname}` (native Metal in PyTorch 2.16)",
                    explanation=(
                        f"On PyTorch < 2.16, `{fname}` incurs legacy MPSGraph or CPU fallback "
                        f"overhead on MPS. PyTorch 2.16 migrated {gain_desc} to native Metal kernels."
                    ),
                    deterministic_fix=(
                        "Upgrade to PyTorch >= 2.16 to run native Metal MPS kernels directly, "
                        "or offload to MLX `mx.compile` if pinned to PyTorch < 2.16."
                    ),
                    native_metal_in_torch="2.16",
                )

            if fname in _UPSAMPLE_2_16_OPS:
                self._add(
                    rule_id="MPS007",
                    severity="MEDIUM",
                    node=node,
                    title=f"Pre-2.16 MPS U-Net upsample forward layout regression (`{fname}`)",
                    explanation=(
                        f"`{fname}` suffered up to a ~5.6x forward layout performance regression "
                        "on MPS prior to PyTorch 2.16 (compared against 2.13) on U-Net spatial paths."
                    ),
                    deterministic_fix=(
                        "Upgrade to PyTorch >= 2.16 (fixed_in_torch='2.16') or enforce contiguous "
                        "NCHW inputs before upsampling on PyTorch < 2.16."
                    ),
                    fixed_in_torch="2.16",
                )

            if fname in {"max_pool2d", "MaxPool2d"} and _extract_max_pool2d_unit_stride(node, fname):
                self._add(
                    rule_id="MPS008",
                    severity="HIGH",
                    node=node,
                    title=f"Pre-2.16 MPS stride-1 `{fname}` can silently swallow NaN values",
                    explanation=(
                        f"On PyTorch < 2.16, MPS `{fname}` with `stride=1` can silently swallow "
                        "NaN activations instead of propagating NaN, masking upstream numerical faults."
                    ),
                    deterministic_fix=(
                        "Upgrade to PyTorch >= 2.16 (where stride-1 max_pool2d properly propagates NaN) "
                        "or run explicit `torch.isnan(x).any()` parity assertions on PyTorch < 2.16."
                    ),
                    fixed_in_torch="2.16",
                )

            if fname == "use_deterministic_algorithms":
                mode_arg: ast.AST | None = node.args[0] if node.args else None
                for kw in node.keywords:
                    if kw.arg == "mode":
                        mode_arg = kw.value
                is_disabled = (
                    isinstance(mode_arg, ast.Constant)
                    and isinstance(mode_arg.value, bool)
                    and mode_arg.value is False
                )
                if not is_disabled:
                    self._deterministic_algo_calls.append(node)

            if fname in _DETERMINISTIC_2_16_GAP_OPS:
                self._deterministic_gap_ops.append((fname, getattr(node, "lineno", 1)))

            if fname in _LARGE_REDUCTION_2_16_OPS:
                self._add(
                    rule_id="MPS010",
                    severity="MEDIUM",
                    node=node,
                    title=f"Pre-2.16 MPS 32-bit reduction indexing risk on large tensors (`{fname}`)",
                    explanation=(
                        f"On PyTorch < 2.16, MPS `{fname}` lacked full 64-bit reduction indexing "
                        "for large tensors exceeding 2^31 - 1 elements. PyTorch 2.16 restored "
                        "64-bit reduction indexing across `norm`/`std`/`var` and `linalg.cross`."
                    ),
                    deterministic_fix=(
                        "Upgrade to PyTorch >= 2.16 for large-tensor (>2^31 - 1 elements) MPS "
                        "reductions, or chunk outer axes on PyTorch < 2.16."
                    ),
                    fixed_in_torch="2.16",
                )

        self.generic_visit(node)

    def _check_simd_alignment(
        self,
        node: ast.Call,
        op_name: str,
        arg_indices: tuple[int, int],
    ) -> None:
        unaligned: list[int] = []
        for idx in arg_indices:
            if idx < len(node.args):
                arg = node.args[idx]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, int):
                    val = arg.value
                    if val > 16 and (val % 32 != 0):
                        unaligned.append(val)
        if unaligned:
            dims_str = ", ".join(str(v) for v in unaligned)
            self._add(
                rule_id="SIMD001",
                severity="LOW",
                node=node,
                title=f"Unaligned {op_name} hidden width ({dims_str}) vs 32-channel Metal SIMD tile",
                explanation=(
                    f"{op_name} uses hidden channel width ({dims_str}) not divisible by 32. "
                    "Apple GPU simdgroup_matrix (8x8) and 32x32 convolution threadgroup tiles "
                    "leave up to 25% ALU lanes idle and misalign 64/128-byte cache lines."
                ),
                deterministic_fix="Pad or design hidden feature widths as multiples of 32 (e.g., 32, 64, 96 -> 128).",
            )

    def finalize_file_checks(self) -> None:
        if self._has_group_norm and self._has_channels_last:
            cl_line = self._has_channels_last[0]
            gn_line = self._has_group_norm[0]
            self.findings.append(
                AuditFinding(
                    rule_id="MPS002",
                    severity="HIGH",
                    file=self.file_label,
                    line=cl_line,
                    col=0,
                    snippet=self._snippet(cl_line),
                    title="GroupNorm combined with torch.channels_last causes MPS layout thrashing",
                    explanation=(
                        f"File uses GroupNorm (line {gn_line}) alongside `torch.channels_last` "
                        f"(line {cl_line}). Unlike CUDA cuDNN, PyTorch MPS GroupNorm frequently "
                        "requires contiguous NCHW, inserting hidden NCHW <-> NHWC copies at every block."
                    ),
                    deterministic_fix=(
                        "Keep GroupNorm-heavy networks in contiguous NCHW on PyTorch MPS, or port "
                        "to MLX where NHWC and fused `fast::group_norm` execute natively."
                    ),
                )
            )

        if self._is_pre_2_16 and self._deterministic_algo_calls:
            det_node = self._deterministic_algo_calls[0]
            gap_desc = (
                ", ".join(f"{op} (line {ln})" for op, ln in self._deterministic_gap_ops[:4])
                if self._deterministic_gap_ops
                else "scatter_reduce, index_reduce, grid_sample/interpolate/pooling backward"
            )
            self._add(
                rule_id="MPS009",
                severity="MEDIUM",
                node=det_node,
                title="Pre-2.16 incomplete MPS deterministic coverage for `use_deterministic_algorithms(True)`",
                explanation=(
                    "On PyTorch < 2.16, `torch.use_deterministic_algorithms(True)` lacks deterministic "
                    f"MPS implementations for {gap_desc}, raising RuntimeError or forcing CPU fallback. "
                    "PyTorch 2.16 added deterministic MPS coverage for these operators."
                ),
                deterministic_fix=(
                    "Upgrade to PyTorch >= 2.16 (fixed_in_torch='2.16'), or pass `warn_only=True` "
                    "when pinned to PyTorch < 2.16."
                ),
                fixed_in_torch="2.16",
            )


def _audit_single_source(
    source_code: str,
    file_label: str,
    torch_version_tuple: tuple[int, int] = (0, 0),
) -> list[AuditFinding]:
    tree = ast.parse(source_code, filename=file_label)
    lines = source_code.splitlines()
    visitor = _PyTorchTrapVisitor(
        file_label=file_label,
        source_lines=lines,
        torch_version_tuple=torch_version_tuple,
    )
    visitor.visit(tree)
    visitor.finalize_file_checks()
    return visitor.findings


def _run_optional_runtime_audit(
    target_path: str,
    entrypoint: str,
    input_shapes: list[list[int]],
    torch_version: str | None = None,
) -> dict[str, Any]:
    """Execute one forward pass under `guard_mps_runtime` to catch cross-file dynamic traps."""
    try:
        import torch  # type: ignore[import-not-found]
    except Exception as exc:
        return {
            "status": "BLOCKED",
            "reason": f"PyTorch unavailable for live runtime hook execution ({exc}).",
            "total_findings": 0,
        }

    from .parity_gate import _load_callable_from_script
    from .runtime_guard import guard_mps_runtime

    p = Path(target_path).expanduser().resolve()
    if not p.is_file():
        return {
            "status": "BLOCKED",
            "reason": f"`runtime_entrypoint` requires a `.py` file target_path, got: {p}",
            "total_findings": 0,
        }

    fn_or_cls = _load_callable_from_script(str(p), entrypoint)
    if isinstance(fn_or_cls, type):
        target_obj = fn_or_cls()
    elif (
        callable(fn_or_cls)
        and not isinstance(fn_or_cls, torch.nn.Module)
        and len(inspect.signature(fn_or_cls).parameters) == 0
    ):
        target_obj = fn_or_cls()
    else:
        target_obj = fn_or_cls

    mod = target_obj if isinstance(target_obj, torch.nn.Module) else None
    if mod is not None:
        mod = mod.eval()

    torch.manual_seed(42)
    inputs = tuple(torch.randn(*s, dtype=torch.float32) for s in input_shapes)
    with torch.no_grad():
        with guard_mps_runtime(
            mod,
            fail_closed=False,
            only_inside_module_forward=(mod is not None),
            torch_version=torch_version,
        ) as guard:
            _ = target_obj(*inputs)
    return guard.summary()


def audit_pytorch_mps_traps(
    target_path: str | None = None,
    source_code: str | None = None,
    working_set_mib_per_sample: float | None = None,
    estimated_slc_mib: float = 12.0,
    runtime_entrypoint: str | None = None,
    runtime_input_shapes: list[list[int]] | None = None,
    *,
    torch_version: str | None = None,
) -> dict[str, Any]:
    """Audit Python source or file/directory for PyTorch MPS, Metal, and Core ML ANE traps.

    When `target_path` (a `.py` script) and `runtime_entrypoint` are both provided, executes a
    live forward pass inside `guard_mps_runtime(..., fail_closed=False)` in addition to static
    AST analysis, catching cross-file or third-party dynamic weight-stride (`MPS001`), layout
    (`MPS002`), implicit sync (`MPS004`), and `float64` (`MPS005`) traps, while applying
    `(major, minor) >= (2, 16)` version gating to PyTorch 2.16 native-Metal / fixed items.
    """
    if not target_path and source_code is None:
        raise ValueError("Provide either target_path (file or directory) or source_code.")

    _, parsed_torch_ver = _detect_torch_version(torch_version)

    all_findings: list[AuditFinding] = []
    scanned_files: list[str] = []
    parse_errors: list[dict[str, str]] = []

    if source_code is not None:
        label = target_path or "<inline_source>"
        scanned_files.append(label)
        try:
            all_findings.extend(
                _audit_single_source(
                    source_code,
                    file_label=label,
                    torch_version_tuple=parsed_torch_ver,
                )
            )
        except SyntaxError as exc:
            parse_errors.append({"file": label, "error": f"SyntaxError line {exc.lineno}: {exc.msg}"})
    else:
        assert target_path is not None
        root = Path(target_path).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Target path does not exist: {root}")

        py_files: list[Path] = []
        if root.is_file():
            py_files = [root]
        else:
            for candidate in sorted(root.rglob("*.py")):
                if any(part in _SKIP_DIRS for part in candidate.parts):
                    continue
                py_files.append(candidate)

        for py_file in py_files:
            rel_label = str(py_file.relative_to(root)) if root.is_dir() else py_file.name
            scanned_files.append(rel_label)
            try:
                text = py_file.read_text(encoding="utf-8")
                all_findings.extend(
                    _audit_single_source(
                        text,
                        file_label=rel_label,
                        torch_version_tuple=parsed_torch_ver,
                    )
                )
            except SyntaxError as exc:
                parse_errors.append(
                    {"file": rel_label, "error": f"SyntaxError line {exc.lineno}: {exc.msg}"}
                )

    severity_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "INFO": 4}
    all_findings.sort(key=lambda f: (severity_order.get(f.severity, 99), f.file, f.line))

    counts_by_severity: dict[str, int] = {k: 0 for k in severity_order}
    counts_by_rule: dict[str, int] = {}
    for f in all_findings:
        counts_by_severity[f.severity] = counts_by_severity.get(f.severity, 0) + 1
        counts_by_rule[f.rule_id] = counts_by_rule.get(f.rule_id, 0) + 1

    result: dict[str, Any] = {
        "status": "FAIL" if counts_by_severity["CRITICAL"] > 0 else "PASS_WITH_WARNINGS"
        if all_findings
        else "CLEAN",
        "files_scanned": len(scanned_files),
        "total_findings": len(all_findings),
        "counts_by_severity": counts_by_severity,
        "counts_by_rule": counts_by_rule,
        "findings": [asdict(f) for f in all_findings],
        "parse_errors": parse_errors,
    }

    if working_set_mib_per_sample is not None and math.isfinite(working_set_mib_per_sample):
        result["slc_batch_recommendation"] = compute_slc_micro_batch(
            slc_mib=estimated_slc_mib,
            working_set_mib_per_sample=working_set_mib_per_sample,
        )

    if runtime_entrypoint is not None and target_path is not None:
        result["runtime_guard"] = _run_optional_runtime_audit(
            target_path=target_path,
            entrypoint=runtime_entrypoint,
            input_shapes=runtime_input_shapes or [[2, 4, 32, 32]],
            torch_version=torch_version,
        )
        rt = result["runtime_guard"]
        if rt.get("status") == "FAIL":
            result["status"] = "FAIL"
        elif result["status"] == "CLEAN" and rt.get("total_findings", 0) > 0:
            result["status"] = "PASS_WITH_WARNINGS"

    return result
