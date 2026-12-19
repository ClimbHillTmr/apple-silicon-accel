"""Regression tests for the PyTorch MPS non-contiguous sliced-weight stride trap (MPS001).

Guards against the silent O(1) numerical corruption observed when slicing Conv2d/Linear weights
along input channels (e.g., `F.conv2d(x, self.stem.weight[:, 1:])`) on Apple Silicon MPS.
Compatible with both `pytest` and `python3 -m unittest`.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from apple_silicon_accel_mcp.ast_auditor import (
    audit_pytorch_mps_traps,
    check_weight_stride_geometry,
    inspect_array_or_tensor_strides,
)
from apple_silicon_accel_mcp.parity_gate import (
    compare_arrays_fail_closed,
    simulate_mps_packed_conv2d_misread,
    verify_numerical_parity,
)


class TestMpsStrideTrapRegression(unittest.TestCase):
    """End-to-end regression suite for MPS sliced-weight outer-stride corruption."""

    def test_ast_catches_inline_sliced_conv2d_and_linear_weights(self) -> None:
        buggy_code = """
import torch.nn as nn
import torch.nn.functional as F

class SplitStemUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(5, 32, kernel_size=3, padding=1)
        self.proj = nn.Linear(64, 32)

    def forward_dynamic(self, x_dyn, tokens):
        h = F.conv2d(x_dyn, self.stem.weight[:, 1:], self.stem.bias, padding=1)
        t = F.linear(tokens, self.proj.weight[:, :32], self.proj.bias)
        return h, t
"""
        report = audit_pytorch_mps_traps(source_code=buggy_code)
        self.assertEqual(report["status"], "FAIL")
        mps001 = [f for f in report["findings"] if f["rule_id"] == "MPS001"]
        self.assertEqual(len(mps001), 2)
        self.assertTrue(all(f["severity"] == "CRITICAL" for f in mps001))

    def test_ast_catches_variable_aliased_and_narrow_sliced_weights(self) -> None:
        aliased_code = """
import torch.nn.functional as F

def dynamic_step(x, stem_weight, stem_bias):
    w_dyn = stem_weight[:, 1:, :, :]
    out1 = F.conv2d(x, w_dyn, stem_bias, padding=1)
    w_narrow = stem_weight.narrow(1, 1, 4).to(x.dtype)
    out2 = F.conv2d(x, weight=w_narrow, bias=stem_bias, padding=1)
    return out1 + out2
"""
        report = audit_pytorch_mps_traps(source_code=aliased_code)
        self.assertEqual(report["status"], "FAIL")
        mps001 = [f for f in report["findings"] if f["rule_id"] == "MPS001"]
        self.assertEqual(len(mps001), 2)
        self.assertIn("assigned on line", mps001[0]["explanation"])

    def test_ast_passes_once_contiguous_is_materialized(self) -> None:
        fixed_code = """
import torch.nn.functional as F

def safe_dynamic_step(x, stem_weight, stem_bias):
    out1 = F.conv2d(x, stem_weight[:, 1:].contiguous(), stem_bias, padding=1)
    w_dyn = stem_weight[:, 1:, :, :]
    w_dyn = w_dyn.contiguous()
    out2 = F.conv2d(x, w_dyn, stem_bias, padding=1)
    return out1 + out2
"""
        report = audit_pytorch_mps_traps(source_code=fixed_code)
        mps001 = [f for f in report["findings"] if f["rule_id"] == "MPS001"]
        self.assertEqual(len(mps001), 0)
        self.assertEqual(report["status"], "CLEAN")

    def test_stride_geometry_identifies_flow_unet_5_to_4_channel_slice(self) -> None:
        # Exact FlowUNet stem geometry: (O=24, I=5, kH=3, kW=3) sliced on dynamic channels [:, 1:]
        full_weight = np.arange(24 * 5 * 3 * 3, dtype=np.float32).reshape(24, 5, 3, 3)
        sliced_view = full_weight[:, 1:, :, :]

        view_report = inspect_array_or_tensor_strides(sliced_view)
        self.assertEqual(view_report["shape"], (24, 4, 3, 3))
        self.assertEqual(view_report["actual_strides"], (45, 9, 3, 1))
        self.assertEqual(view_report["expected_strides"], (36, 9, 3, 1))
        self.assertFalse(view_report["is_dense_contiguous"])
        self.assertTrue(view_report["has_outer_channel_stride_trap"])
        self.assertEqual(view_report["outer_stride_excess_elements"], 9)

        # Materializing contiguous buffer eliminates the outer-stride excess
        dense_copy = np.ascontiguousarray(sliced_view)
        fixed_report = inspect_array_or_tensor_strides(dense_copy)
        self.assertTrue(fixed_report["is_dense_contiguous"])
        self.assertFalse(fixed_report["has_outer_channel_stride_trap"])
        self.assertEqual(fixed_report["actual_strides"], (36, 9, 3, 1))
        self.assertEqual(fixed_report["outer_stride_excess_elements"], 0)

        # Singleton out_channels=1 does not misread subsequent channels
        singleton_report = check_weight_stride_geometry(shape=(1, 4, 3, 3), item_strides=(45, 9, 3, 1))
        self.assertFalse(singleton_report["has_outer_channel_stride_trap"])

    def test_packed_stride_misread_causes_silent_o1_corruption_caught_by_parity_gate(self) -> None:
        rng = np.random.default_rng(2026)
        x_dyn = rng.standard_normal((2, 4, 32, 32)).astype(np.float32)
        full_stem_w = rng.standard_normal((24, 5, 3, 3)).astype(np.float32)
        stem_bias = rng.standard_normal((24,)).astype(np.float32) * 0.1

        ref_out, corrupted_out = simulate_mps_packed_conv2d_misread(
            x=x_dyn,
            full_weight=full_stem_w,
            in_channel_slice=slice(1, 5),
            bias=stem_bias,
            padding=1,
        )

        # 1. Both outputs are completely finite (zero NaN/Inf -> silent corruption!)
        self.assertTrue(np.all(np.isfinite(corrupted_out)))

        # 2. Output channel 0 matches exactly because pointer offset starts at W[0, 1, 0, 0]
        ch0_max_err = float(np.max(np.abs(ref_out[:, 0] - corrupted_out[:, 0])))
        self.assertLess(ch0_max_err, 1e-6)

        # 3. Output channels 1..23 suffer O(1) phase-shifted weight corruption
        ch1_plus_rmse = float(np.sqrt(np.mean((ref_out[:, 1:] - corrupted_out[:, 1:]) ** 2)))
        self.assertGreater(ch1_plus_rmse, 1.0)

        # 4. Fail-closed parity gate MUST reject the corrupted output and pinpoint channel 1
        gate_fail = compare_arrays_fail_closed(
            reference=ref_out,
            candidate=corrupted_out,
            rmse_tol=1e-3,
            max_abs_tol=1e-2,
        )
        self.assertEqual(gate_fail["status"], "FAIL")
        self.assertFalse(gate_fail["passed"])
        self.assertEqual(gate_fail["divergence_locator"]["first_divergent_channel"], 1)

        # 5. Artifact-mode `verify_numerical_parity` also fails closed on corrupted npy and passes on contiguous fix
        with tempfile.TemporaryDirectory() as tmp:
            ref_path = str(Path(tmp) / "ref.npy")
            bad_path = str(Path(tmp) / "bad.npy")
            good_path = str(Path(tmp) / "good.npy")
            np.save(ref_path, ref_out)
            np.save(bad_path, corrupted_out)
            np.save(good_path, ref_out.copy())

            bad_res = verify_numerical_parity(reference_npy_path=ref_path, candidate_npy_path=bad_path)
            self.assertEqual(bad_res["status"], "FAIL")
            self.assertFalse(bad_res["passed"])

            good_res = verify_numerical_parity(reference_npy_path=ref_path, candidate_npy_path=good_path)
            self.assertEqual(good_res["status"], "PASS")
            self.assertTrue(good_res["passed"])
            self.assertEqual(good_res["metrics"]["rmse"], 0.0)

    def test_live_pytorch_mps_contiguous_conv2d_parity_when_available(self) -> None:
        try:
            import torch  # type: ignore[import-not-found]
            import torch.nn.functional as F  # type: ignore[import-not-found]
        except Exception:
            self.skipTest("PyTorch not installed in current test environment.")

        if not torch.backends.mps.is_available():
            self.skipTest("MPS IOAccelerator unavailable in current process (Seatbelt sandbox or non-Mac CI).")

        torch.manual_seed(7)
        x_cpu = torch.randn(2, 4, 32, 32, dtype=torch.float32)
        w_cpu = torch.randn(24, 5, 3, 3, dtype=torch.float32)
        b_cpu = torch.randn(24, dtype=torch.float32)

        ref = F.conv2d(x_cpu, w_cpu[:, 1:].contiguous(), b_cpu, padding=1).numpy()

        x_mps = x_cpu.to("mps")
        w_mps = w_cpu.to("mps")
        b_mps = b_cpu.to("mps")
        cand = F.conv2d(x_mps, w_mps[:, 1:].contiguous(), b_mps, padding=1).cpu().numpy()

        gate = compare_arrays_fail_closed(ref, cand, rmse_tol=1e-4, max_abs_tol=1e-3)
        self.assertEqual(gate["status"], "PASS", msg=gate["reason"])


if __name__ == "__main__":
    unittest.main()
