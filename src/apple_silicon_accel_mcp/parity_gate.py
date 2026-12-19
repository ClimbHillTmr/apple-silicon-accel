"""Fail-closed numerical parity gate comparing candidate Apple Silicon backends against CPU fp32."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np


def simulate_mps_packed_conv2d_misread(
    x: np.ndarray,
    full_weight: np.ndarray,
    in_channel_slice: slice,
    bias: np.ndarray | None = None,
    stride: int = 1,
    padding: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically reproduce true strided Conv2d vs packed-stride misread on sliced weights.

    When ``w_sub = full_weight[:, in_channel_slice, :, :]`` has shape ``(O, I_sub, kH, kW)``
    with ``I_sub < I_full``, its data pointer begins at ``full_weight[0, start, 0, 0]`` while
    its true outer channel stride remains ``I_full * kH * kW``. A kernel that erroneously reads
    ``O * I_sub * kH * kW`` contiguous elements starting at ``w_sub.data_ptr()`` computes the
    exact channel `o = 0` response but phase-shifts every channel `o >= 1` by
    ``o * (I_full - I_sub) * kH * kW`` elements.

    Returns ``(reference_true_conv, corrupted_packed_misread_conv)`` in ``float32``.
    """
    x_f32 = np.asarray(x, dtype=np.float32)
    w_full_f32 = np.ascontiguousarray(full_weight, dtype=np.float32)
    w_sliced_view = w_full_f32[:, in_channel_slice, :, :]
    out_ch, in_sub, kh, kw = w_sliced_view.shape

    if x_f32.ndim != 4 or x_f32.shape[1] != in_sub:
        raise ValueError(
            f"Expected input x of shape (B, {in_sub}, H, W), got {x_f32.shape}"
        )

    # Exact dense reference: materialize .contiguous()
    w_true = np.ascontiguousarray(w_sliced_view, dtype=np.float32)

    # Exact model of linear-buffer misread starting at first sliced element offset:
    flat_full = w_full_f32.reshape(-1)
    start_idx, _, step = in_channel_slice.indices(w_full_f32.shape[1])
    if step != 1:
        raise ValueError("Packed-stride misread reproduction expects unit channel slice step=1.")
    start_offset = start_idx * kh * kw
    needed = out_ch * in_sub * kh * kw
    w_misread = flat_full[start_offset : start_offset + needed].reshape(out_ch, in_sub, kh, kw)

    ref_out = _numpy_conv2d_nchw(x_f32, w_true, bias=bias, stride=stride, padding=padding)
    corrupt_out = _numpy_conv2d_nchw(x_f32, w_misread, bias=bias, stride=stride, padding=padding)
    return ref_out, corrupt_out


def _numpy_conv2d_nchw(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    stride: int = 1,
    padding: int = 0,
) -> np.ndarray:
    """Pure NumPy fp32 NCHW 2D cross-correlation matching torch.nn.functional.conv2d."""
    batch, in_ch, h, w = x.shape
    out_ch, w_in_ch, kh, kw = weight.shape
    if in_ch != w_in_ch:
        raise ValueError(f"Channel mismatch: x has {in_ch}, weight has {w_in_ch}")

    if padding > 0:
        x_pad = np.pad(
            x,
            ((0, 0), (0, 0), (padding, padding), (padding, padding)),
            mode="constant",
        )
    else:
        x_pad = x

    out_h = (x_pad.shape[2] - kh) // stride + 1
    out_w = (x_pad.shape[3] - kw) // stride + 1
    windows = np.lib.stride_tricks.sliding_window_view(x_pad, (kh, kw), axis=(2, 3))
    windows = windows[:, :, ::stride, ::stride, :, :]
    # windows: (B, I, out_h, out_w, kh, kw), weight: (O, I, kh, kw)
    out = np.einsum("bihwuv,oiuv->bohw", windows, weight, optimize=True).astype(np.float32)
    if bias is not None:
        b_arr = np.asarray(bias, dtype=np.float32).reshape(1, out_ch, 1, 1)
        out = out + b_arr
    return out


def compare_arrays_fail_closed(
    reference: np.ndarray,
    candidate: np.ndarray,
    rmse_tol: float = 1e-3,
    max_abs_tol: float = 1e-2,
    anchor_mask: np.ndarray | None = None,
    anchor_abs_tol: float = 1e-6,
) -> dict[str, Any]:
    """Compare candidate output array against deterministic CPU fp32 reference (fail-closed)."""
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)

    if ref.shape != cand.shape:
        return {
            "status": "FAIL",
            "passed": False,
            "fail_closed": True,
            "reason": f"Shape mismatch: reference {ref.shape} != candidate {cand.shape}",
        }

    if not np.all(np.isfinite(ref)):
        return {
            "status": "FAIL",
            "passed": False,
            "fail_closed": True,
            "reason": "Reference output contains NaN or Inf values.",
        }

    if not np.all(np.isfinite(cand)):
        non_finite_count = int(np.size(cand) - np.count_nonzero(np.isfinite(cand)))
        return {
            "status": "FAIL",
            "passed": False,
            "fail_closed": True,
            "reason": f"Candidate output contains {non_finite_count} NaN/Inf values.",
        }

    diff = np.abs(cand - ref)
    rmse = float(np.sqrt(np.mean((cand - ref) ** 2)))
    max_abs_err = float(np.max(diff)) if diff.size > 0 else 0.0
    mean_abs_err = float(np.mean(diff)) if diff.size > 0 else 0.0

    ref_norm = float(np.linalg.norm(ref.ravel()))
    diff_norm = float(np.linalg.norm((cand - ref).ravel()))
    rel_l2 = diff_norm / max(ref_norm, 1e-12)

    cand_norm = float(np.linalg.norm(cand.ravel()))
    if ref_norm > 0 and cand_norm > 0:
        cosine_sim = float(np.dot(ref.ravel(), cand.ravel()) / (ref_norm * cand_norm))
    else:
        cosine_sim = 1.0 if diff_norm == 0.0 else 0.0

    max_flat_idx = int(np.argmax(diff)) if diff.size > 0 else 0
    max_coords = [int(c) for c in np.unravel_index(max_flat_idx, diff.shape)] if diff.size > 0 else []

    divergent_mask = diff > max_abs_tol
    first_divergent_coords: list[int] | None = None
    if np.any(divergent_mask):
        first_flat = int(np.argmax(divergent_mask))
        first_divergent_coords = [int(c) for c in np.unravel_index(first_flat, diff.shape)]

    # Channel-wise profile for 2D (B, C) or 4D (B, C, H, W) tensors
    per_channel_rmse: list[float] | None = None
    first_divergent_channel: int | None = None
    if diff.ndim >= 2 and diff.shape[1] <= 512:
        axes = tuple(i for i in range(diff.ndim) if i != 1)
        ch_rmse = np.sqrt(np.mean((cand - ref) ** 2, axis=axes))
        per_channel_rmse = [round(float(v), 8) for v in ch_rmse]
        for ch_idx, ch_val in enumerate(ch_rmse):
            if ch_val > rmse_tol:
                first_divergent_channel = ch_idx
                break

    anchor_max_err: float | None = None
    anchor_ok = True
    if anchor_mask is not None:
        mask_bool = np.asarray(anchor_mask, dtype=bool)
        if mask_bool.shape != diff.shape:
            return {
                "status": "FAIL",
                "passed": False,
                "fail_closed": True,
                "reason": f"anchor_mask shape {mask_bool.shape} != output shape {diff.shape}",
            }
        anchor_max_err = float(np.max(diff[mask_bool])) if np.any(mask_bool) else 0.0
        anchor_ok = anchor_max_err <= anchor_abs_tol

    passed = (rmse <= rmse_tol) and (max_abs_err <= max_abs_tol) and anchor_ok
    reasons: list[str] = []
    if rmse > rmse_tol:
        reasons.append(f"RMSE {rmse:.6g} > rmse_tol {rmse_tol:.6g}")
    if max_abs_err > max_abs_tol:
        reasons.append(f"max_abs_err {max_abs_err:.6g} > max_abs_tol {max_abs_tol:.6g}")
    if not anchor_ok and anchor_max_err is not None:
        reasons.append(
            f"anchor_max_err {anchor_max_err:.6g} > anchor_abs_tol {anchor_abs_tol:.6g}"
        )

    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "fail_closed": True,
        "shape": list(ref.shape),
        "metrics": {
            "rmse": rmse,
            "max_abs_err": max_abs_err,
            "mean_abs_err": mean_abs_err,
            "relative_l2_err": rel_l2,
            "cosine_similarity": cosine_sim,
            "anchor_max_abs_err": anchor_max_err,
        },
        "tolerances": {
            "rmse_tol": rmse_tol,
            "max_abs_tol": max_abs_tol,
            "anchor_abs_tol": anchor_abs_tol if anchor_mask is not None else None,
        },
        "divergence_locator": {
            "max_error_coordinates": max_coords,
            "first_divergent_coordinates": first_divergent_coords,
            "first_divergent_channel": first_divergent_channel,
            "per_channel_rmse": per_channel_rmse,
        },
        "reason": "All numerical parity gates passed." if passed else "; ".join(reasons),
    }


def _load_callable_from_script(script_path: str, entrypoint: str) -> Any:
    path = Path(script_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Script not found: {path}")
    spec = importlib.util.spec_from_file_location(f"_user_mod_{path.stem}", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, entrypoint):
        raise AttributeError(f"Entrypoint '{entrypoint}' not found in {path}")
    return getattr(mod, entrypoint)


def _load_npy_or_npz(file_path: str) -> np.ndarray:
    path = Path(file_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Array file not found: {path}")
    loaded = np.load(str(path), allow_pickle=False)
    if isinstance(loaded, np.ndarray):
        return loaded
    keys = list(loaded.files)
    if not keys:
        raise ValueError(f"NPZ archive {path} contains no arrays.")
    return loaded[keys[0]]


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
    """Run fail-closed numerical parity verification against a deterministic CPU float32 baseline.

    Supports either:
    1. Saved `.npy`/`.npz` output artifacts (`reference_npy_path` + `candidate_npy_path`), or
    2. Live script execution (`script_path` + `reference_entrypoint`, comparing against either
       `candidate_entrypoint` or moving a PyTorch `nn.Module` to `candidate_backend` such as
       `"mps_fp32"` or `"mps_fp16"`).
    """
    if reference_npy_path and candidate_npy_path:
        ref_arr = _load_npy_or_npz(reference_npy_path)
        cand_arr = _load_npy_or_npz(candidate_npy_path)
        report = compare_arrays_fail_closed(
            reference=ref_arr,
            candidate=cand_arr,
            rmse_tol=rmse_tol,
            max_abs_tol=max_abs_tol,
        )
        report["mode"] = "artifact_npy"
        return report

    if not script_path or not reference_entrypoint:
        raise ValueError(
            "Provide either (reference_npy_path, candidate_npy_path) or "
            "(script_path, reference_entrypoint)."
        )

    shapes = input_shapes or [[1, 8, 32, 32]]
    rng = np.random.default_rng(seed)
    np_inputs = [rng.standard_normal(tuple(s)).astype(np.float32) for s in shapes]

    ref_obj = _load_callable_from_script(script_path, reference_entrypoint)

    # Case 2A: Two Python entrypoints (e.g. PyTorch CPU reference vs MLX or custom kernel callable)
    if candidate_entrypoint:
        cand_obj = _load_callable_from_script(script_path, candidate_entrypoint)
        ref_out = _invoke_callable_to_numpy(ref_obj, np_inputs, seed=seed)
        cand_out = _invoke_callable_to_numpy(cand_obj, np_inputs, seed=seed)
        report = compare_arrays_fail_closed(
            reference=ref_out,
            candidate=cand_out,
            rmse_tol=rmse_tol,
            max_abs_tol=max_abs_tol,
        )
        report["mode"] = "dual_entrypoint"
        report["reference_entrypoint"] = reference_entrypoint
        report["candidate_entrypoint"] = candidate_entrypoint
        return report

    # Case 2B: Single PyTorch nn.Module factory evaluated on CPU fp32 vs MPS
    try:
        import torch  # type: ignore[import-not-found]
    except Exception as exc:
        return {
            "status": "BLOCKED",
            "passed": False,
            "fail_closed": True,
            "reason": f"PyTorch is not installed in this Python environment: {exc}",
        }

    torch.manual_seed(seed)
    model = ref_obj() if isinstance(ref_obj, type) or not hasattr(ref_obj, "parameters") else ref_obj
    if not isinstance(model, torch.nn.Module):
        return {
            "status": "BLOCKED",
            "passed": False,
            "fail_closed": True,
            "reason": (
                f"Entrypoint '{reference_entrypoint}' did not return a torch.nn.Module. "
                "Provide `candidate_entrypoint` to compare general Python/MLX functions."
            ),
        }

    model_cpu = model.eval().to(device="cpu", dtype=torch.float32)
    t_inputs_cpu = [torch.from_numpy(arr) for arr in np_inputs]
    with torch.no_grad():
        ref_tensor = model_cpu(*t_inputs_cpu)
    ref_out = ref_tensor.detach().cpu().to(torch.float32).numpy()

    backend_key = candidate_backend.lower()
    if backend_key.startswith("mps"):
        if not torch.backends.mps.is_available():
            return {
                "status": "BLOCKED",
                "passed": False,
                "fail_closed": True,
                "candidate_backend": candidate_backend,
                "reason": (
                    "torch.backends.mps.is_available() is False (likely blocked by Seatbelt "
                    "IOAccelerator sandbox). Run apple-silicon-accel-mcp in macOS user space."
                ),
            }
        target_dtype = torch.float16 if "fp16" in backend_key else torch.float32
        import copy

        model_mps = copy.deepcopy(model_cpu).to(device="mps", dtype=target_dtype).eval()
        t_inputs_mps = [t.to(device="mps", dtype=target_dtype) for t in t_inputs_cpu]
        with torch.no_grad():
            cand_tensor = model_mps(*t_inputs_mps)
            torch.mps.synchronize()
        cand_out = cand_tensor.detach().cpu().to(torch.float32).numpy()
    elif backend_key == "cpu_fp16":
        import copy

        model_fp16 = copy.deepcopy(model_cpu).to(device="cpu", dtype=torch.float16).eval()
        t_inputs_fp16 = [t.to(dtype=torch.float16) for t in t_inputs_cpu]
        with torch.no_grad():
            cand_tensor = model_fp16(*t_inputs_fp16)
        cand_out = cand_tensor.detach().cpu().to(torch.float32).numpy()
    else:
        return {
            "status": "BLOCKED",
            "passed": False,
            "fail_closed": True,
            "candidate_backend": candidate_backend,
            "reason": (
                f"Unsupported automatic backend '{candidate_backend}'. Supported automatic "
                "PyTorch backends: 'mps_fp32', 'mps_fp16', 'cpu_fp16', or supply "
                "`candidate_entrypoint` for MLX / Core ML runners."
            ),
        }

    report = compare_arrays_fail_closed(
        reference=ref_out,
        candidate=cand_out,
        rmse_tol=rmse_tol,
        max_abs_tol=max_abs_tol,
    )
    report["mode"] = "pytorch_backend_parity"
    report["candidate_backend"] = candidate_backend
    return report


def _invoke_callable_to_numpy(fn_or_cls: Any, np_inputs: list[np.ndarray], seed: int) -> np.ndarray:
    np.random.seed(seed)
    target = fn_or_cls() if isinstance(fn_or_cls, type) else fn_or_cls
    out = target(*np_inputs)
    if isinstance(out, np.ndarray):
        return out
    if hasattr(out, "detach") and hasattr(out, "cpu"):
        return out.detach().cpu().numpy()
    return np.asarray(out)
