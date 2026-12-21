"""Unit & integration tests for the one-line PyTorch runtime hook (`guard_mps_runtime`).

Verifies dynamic interception during real `forward()` execution across arbitrary third-party
or cross-file PyTorch modules:
- `MPS001`: Non-contiguous sliced `F.conv2d` / `F.linear` weight outer-stride corruption + hot-healing
- `MPS002`: Runtime `torch.channels_last` 4D activations entering `GroupNorm`
- `MPS004`: Implicit host-device syncs (`.item()`, `.cpu()`, `.numpy()`, `bool(t)`, `nonzero`) inside `forward`
- `MPS005`: Runtime `torch.float64` / `.double()` casts and operands
- Zero hook leakage after `with guard_mps_runtime(model):` exits
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from apple_silicon_accel_mcp import (
    MpsRuntimeTrapError,
    RuntimeTrapFinding,
    audit_pytorch_mps_traps,
    guard_mps_runtime,
)

try:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    _HAS_TORCH = True
except Exception:  # pragma: no cover - bare CI test-matrix without PyTorch
    _HAS_TORCH = False


class TestRuntimeGuardMetadata(unittest.TestCase):
    """Pure-Python contract tests that execute even when PyTorch is not installed."""

    def test_error_formatting_includes_rule_module_and_location(self) -> None:
        finding = RuntimeTrapFinding(
            rule_id="MPS001",
            severity="CRITICAL",
            op_name="conv2d",
            module_path="encoder.stem",
            file="third_party_unet.py",
            line=42,
            title="Runtime non-contiguous weight tensor dispatched to conv2d",
            explanation="Weight shape=(24, 4, 3, 3) has outer channel stride excess=9.",
            deterministic_fix="Call `.contiguous()` on the sliced weight view.",
            tensor_shape=(24, 4, 3, 3),
            actual_strides=(45, 9, 3, 1),
            expected_strides=(36, 9, 3, 1),
        )
        err = MpsRuntimeTrapError(finding)
        msg = str(err)
        self.assertIn("[MPS001 CRITICAL]", msg)
        self.assertIn("module=encoder.stem", msg)
        self.assertIn("third_party_unet.py:42", msg)


@unittest.skipUnless(_HAS_TORCH, "PyTorch required for live runtime forward-hook tests")
class TestGuardMpsRuntimeLiveHooks(unittest.TestCase):
    """Live PyTorch `TorchFunctionMode` + `nn.Module` hook tests."""

    def test_catches_cross_function_dynamic_sliced_conv_and_linear_weights_mps001(self) -> None:
        # Simulate a third-party helper returning a sliced weight bank across helper boundaries
        def external_weight_provider(bank: torch.Tensor) -> torch.Tensor:
            return bank[:, 1:, :, :]  # outer stride=45 vs dense 36!

        class ThirdPartyStem(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight_bank = nn.Parameter(torch.randn(24, 5, 3, 3))
                self.bias = nn.Parameter(torch.zeros(24))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                w = external_weight_provider(self.weight_bank)
                return F.conv2d(x, w, self.bias, padding=1)

        class OuterModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.stem = ThirdPartyStem()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.stem(x)

        model = OuterModel().eval()
        x = torch.randn(2, 4, 16, 16)

        # 1. Default fail_closed=True MUST immediately raise MpsRuntimeTrapError with submodule path
        with self.assertRaises(MpsRuntimeTrapError) as ctx:
            with guard_mps_runtime(model):
                _ = model(x)

        finding = ctx.exception.finding
        self.assertEqual(finding.rule_id, "MPS001")
        self.assertEqual(finding.severity, "CRITICAL")
        self.assertEqual(finding.module_path, "stem")
        self.assertEqual(finding.tensor_shape, (24, 4, 3, 3))
        self.assertEqual(finding.actual_strides, (45, 9, 3, 1))
        self.assertEqual(finding.expected_strides, (36, 9, 3, 1))

        # 2. Verify hooks were 100% detached on exception exit (zero leaked forward hooks)
        for sub in model.modules():
            self.assertEqual(len(sub._forward_pre_hooks), 0)
            self.assertEqual(len(sub._forward_hooks), 0)

    def test_auto_fix_contiguous_heals_mps001_on_the_fly_with_exact_parity(self) -> None:
        torch.manual_seed(101)

        class SlicedConvAndLinearModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv_bank = nn.Parameter(torch.randn(16, 5, 3, 3))
                self.lin_bank = nn.Parameter(torch.randn(8, 20))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = F.conv2d(x, self.conv_bank[:, 1:], padding=1)
                pooled = h.mean(dim=(2, 3))
                return F.linear(pooled, self.lin_bank[:, 4:])

        model = SlicedConvAndLinearModel().eval()
        x = torch.randn(2, 4, 16, 16)

        with torch.no_grad():
            expected = F.linear(
                F.conv2d(x, model.conv_bank[:, 1:].contiguous(), padding=1).mean(dim=(2, 3)),
                model.lin_bank[:, 4:].contiguous(),
            )
            with guard_mps_runtime(model, auto_fix_contiguous=True) as guard:
                healed_out = model(x)

        report = guard.summary()
        self.assertEqual(report["status"], "HEALED")
        self.assertEqual(report["auto_fixes_applied"], 2)
        self.assertEqual(report["counts_by_rule"].get("MPS001"), 2)
        self.assertTrue(torch.allclose(healed_out, expected, atol=1e-6))

    def test_catches_groupnorm_channels_last_sync_and_float64_traps(self) -> None:
        classLeakyThirdPartyBlock = type  # avoid unused lint; define explicit class below
        del classLeakyThirdPartyBlock

        class LeakyThirdPartyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = nn.Conv2d(8, 8, kernel_size=3, padding=1)
                self.gn = nn.GroupNorm(2, 8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # MPS002: channels_last tensor entering GroupNorm
                h = self.conv(x).to(memory_format=torch.channels_last)
                h = self.gn(h)
                # MPS004: Python scalar syncs inside forward()
                if h.mean() > -1e9:
                    _ = h[0, 0, 0, 0].item()
                _ = h.detach().cpu().numpy()
                # MPS005: Runtime float64 promotion
                h64 = h.double() + torch.zeros((1,), dtype=torch.float64)
                return h64.float()

        model = LeakyThirdPartyModel().eval()
        x = torch.randn(2, 8, 16, 16)

        # 1. Audit mode (fail_closed=False) collects MPS002, MPS004, and MPS005
        with guard_mps_runtime(model, fail_closed=False) as guard:
            out = model(x)
            # Outer-scope .item() AFTER model(x) returns must NOT be falsely blamed on model.forward
            _outer_scalar = out.mean().item()
            self.assertTrue(isinstance(_outer_scalar, float))

        summary = guard.summary()
        self.assertEqual(summary["status"], "PASS_WITH_WARNINGS")
        rules = set(summary["counts_by_rule"].keys())
        self.assertIn("MPS002", rules)
        self.assertIn("MPS004", rules)
        self.assertIn("MPS005", rules)

        # Verify none of the MPS004 findings came from `_outer_scalar` (all have non-empty module_path)
        mps004_findings = [f for f in summary["findings"] if f["rule_id"] == "MPS004"]
        self.assertGreaterEqual(len(mps004_findings), 3)  # __bool__, item, cpu, numpy
        self.assertTrue(all(f["module_path"] != "" for f in mps004_findings))

        # 2. Strict mode (strict=True) fails closed immediately on HIGH severity traps too
        with self.assertRaises(MpsRuntimeTrapError) as strict_ctx:
            with guard_mps_runtime(model, strict=True):
                _ = model(x)
        self.assertIn(strict_ctx.exception.finding.rule_id, {"MPS002", "MPS004", "MPS005"})

    def test_mcp_audit_tool_catches_cross_file_dynamic_trap_invisible_to_static_ast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # File 1: slices weight tensor without calling F.conv2d
            (tmp_path / "weight_bank_lib.py").write_text(
                "def fetch_dynamic_kernel(bank):\n"
                "    return bank[:, 1:, :, :]\n",
                encoding="utf-8",
            )
            # File 2: calls F.conv2d on opaque variable returned from File 1 (static AST sees no slice!)
            model_file = tmp_path / "consumer_model.py"
            model_file.write_text(
                "import torch\n"
                "import torch.nn as nn\n"
                "import torch.nn.functional as F\n"
                "from weight_bank_lib import fetch_dynamic_kernel\n\n"
                "class CrossFileUNet(nn.Module):\n"
                "    def __init__(self):\n"
                "        super().__init__()\n"
                "        self.bank = nn.Parameter(torch.randn(32, 5, 3, 3))\n\n"
                "    def forward(self, x):\n"
                "        k = fetch_dynamic_kernel(self.bank)\n"
                "        return F.conv2d(x, k, padding=1)\n",
                encoding="utf-8",
            )

            # Static-only scan of consumer_model.py cannot see the cross-file slice
            static_only = audit_pytorch_mps_traps(target_path=str(model_file))
            self.assertEqual(static_only["status"], "CLEAN")

            # Hybrid Static + Runtime Hook audit catches MPS001 red-handed!
            sys.path.insert(0, str(tmp_path))
            try:
                hybrid = audit_pytorch_mps_traps(
                    target_path=str(model_file),
                    runtime_entrypoint="CrossFileUNet",
                    runtime_input_shapes=[[2, 4, 16, 16]],
                )
            finally:
                sys.path.remove(str(tmp_path))

            self.assertEqual(hybrid["status"], "FAIL")
            self.assertEqual(hybrid["runtime_guard"]["status"], "FAIL")
            self.assertEqual(hybrid["runtime_guard"]["counts_by_rule"].get("MPS001"), 1)


if __name__ == "__main__":
    unittest.main()
