"""Regression tests for PyTorch 2.16 version gating (`< 2.16` vs `>= 2.16`) and MPS hardware smoke checks.

Covers:
1. `_parse_torch_version` resilience across release, `.dev`, `rc`, `a0`, and `+local` tags.
2. `MPS_RULE_CATALOG` metadata (`native_metal_in_torch="2.16"`, `fixed_in_torch="2.16"`, and
   unconditional core guards `MPS001`–`MPS005`, `SIMD001`, `ANE001`).
3. Mocked `torch.__version__` switching (`< 2.16` vs `>= 2.16`) across both `audit_pytorch_mps_traps`
   and `guard_mps_runtime`, verifying `MPS006`–`MPS010` suppression in `2.16+` while preserving
   unconditional `MPS001` (including `auto_fix_contiguous=True`), `MPS002`, `MPS003`, `MPS004`, `MPS005`.
4. Hardware guard smoke tests (skipped when `MPS` is unavailable or `torch < 2.16`):
   - `F.max_pool2d(..., stride=1)` proper `NaN` propagation on MPS in `2.16+`.
   - `torch.use_deterministic_algorithms(True)` MPS `F.interpolate` + pooling backward in `2.16+`.
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import apple_silicon_accel_mcp.runtime_guard as rg_mod
from apple_silicon_accel_mcp import (
    MPS_RULE_CATALOG,
    MpsRuntimeTrapError,
    _parse_torch_version,
    audit_pytorch_mps_traps,
    guard_mps_runtime,
)

try:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    _HAS_TORCH = True
except Exception:  # pragma: no cover - bare CI matrix without PyTorch
    _HAS_TORCH = False


_PRE_2_16_SAMPLE_SOURCE = """
import torch
import torch.nn as nn
import torch.nn.functional as F

def run_pre_216_ops(x, q, k, v, idx, src, vec3):
    torch.use_deterministic_algorithms(True)
    attn = F.scaled_dot_product_attention(q, k, v)
    spec = torch.fft.rfft2(x)
    ln = F.layer_norm(x, (8, 8))
    rnn = nn.LSTM(16, 16, batch_first=True)
    up = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
    pooled = F.max_pool2d(up, kernel_size=3, stride=1, padding=1)
    out_sr = torch.zeros(4).scatter_reduce(0, idx, src, reduce="sum")
    c = torch.linalg.cross(vec3, vec3)
    s = x.std()
    return attn, spec, ln, rnn, pooled, out_sr, c, s
"""

_UNCONDITIONAL_CORE_TRAPS_SOURCE = """
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class UnconditionalCoreModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bank = nn.Parameter(torch.randn(32, 5, 3, 3))
        self.gn = nn.GroupNorm(8, 32)

    def forward(self, x):
        x = x.to(memory_format=torch.channels_last)
        buf = np.zeros((2, 2), dtype=np.float64)
        vals = []
        for _ in range(2):
            with torch.autocast("mps", dtype=torch.bfloat16):
                h = F.conv2d(x, self.bank[:, 1:], padding=1)
                y = self.gn(h)
            vals.append(y.mean().item())
        return vals, buf
"""


class TestTorchVersionParserAndRuleCatalog(unittest.TestCase):
    """Pure-Python parser, catalog, and static AST version-gating tests."""

    def test_parse_torch_version_handles_release_dev_rc_and_invalid_strings(self) -> None:
        self.assertEqual(_parse_torch_version("2.16.0"), (2, 16))
        self.assertEqual(_parse_torch_version("2.16"), (2, 16))
        self.assertEqual(_parse_torch_version("2.16.0.dev20261201"), (2, 16))
        self.assertEqual(_parse_torch_version("2.16.0rc1+cpu"), (2, 16))
        self.assertEqual(_parse_torch_version("2.16.0a0+git9f8e7d6"), (2, 16))
        self.assertEqual(_parse_torch_version("2.7.1"), (2, 7))
        self.assertEqual(_parse_torch_version("2.7.1.post1"), (2, 7))
        # Fail-closed fallback on missing/malformed strings -> (0, 0) < (2, 16)
        self.assertEqual(_parse_torch_version(None), (0, 0))
        self.assertEqual(_parse_torch_version(""), (0, 0))
        self.assertEqual(_parse_torch_version("unknown"), (0, 0))

    def test_mps_rule_catalog_marks_2_16_metadata_and_unconditional_core_guards(self) -> None:
        for core_id in ("MPS001", "MPS002", "MPS003", "MPS004", "MPS005", "SIMD001", "ANE001"):
            spec = MPS_RULE_CATALOG[core_id]
            self.assertTrue(spec.unconditional, f"{core_id} must remain unconditional")
            self.assertIsNone(spec.fixed_in_torch)
            self.assertIsNone(spec.native_metal_in_torch)

        self.assertFalse(MPS_RULE_CATALOG["MPS006"].unconditional)
        self.assertEqual(MPS_RULE_CATALOG["MPS006"].native_metal_in_torch, "2.16")

        for fixed_id in ("MPS007", "MPS008", "MPS009", "MPS010"):
            spec = MPS_RULE_CATALOG[fixed_id]
            self.assertFalse(spec.unconditional, f"{fixed_id} must be version-gated")
            self.assertEqual(spec.fixed_in_torch, "2.16")

    def test_static_ast_switches_between_pre_2_16_and_2_16_plus(self) -> None:
        # 1. Pre-2.16 emits MPS006..MPS010 with exact metadata tags
        pre_report = audit_pytorch_mps_traps(
            source_code=_PRE_2_16_SAMPLE_SOURCE,
            torch_version="2.7.1",
        )
        pre_rules = set(pre_report["counts_by_rule"].keys())
        self.assertEqual(pre_rules, {"MPS006", "MPS007", "MPS008", "MPS009", "MPS010"})
        for f in pre_report["findings"]:
            if f["rule_id"] == "MPS006":
                self.assertEqual(f["native_metal_in_torch"], "2.16")
            else:
                self.assertEqual(f["fixed_in_torch"], "2.16")

        # Verify stride=2 MaxPool2d does NOT falsely trigger stride-1 MPS008 on < 2.16
        stride2_only = audit_pytorch_mps_traps(
            source_code=(
                "import torch.nn as nn\n"
                "import torch.nn.functional as F\n"
                "m = nn.MaxPool2d(2)\n"
                "def f(x):\n"
                "    return F.max_pool2d(x, kernel_size=2, stride=2)\n"
            ),
            torch_version="2.7.1",
        )
        self.assertEqual(stride2_only["status"], "CLEAN")

        # 2. PyTorch >= 2.16 (including rc/dev tags) suppresses all MPS006..MPS010 warnings
        for ver_216 in ("2.16.0", "2.16.0rc1", "2.16.0.dev20261217", "2.17.0"):
            post_report = audit_pytorch_mps_traps(
                source_code=_PRE_2_16_SAMPLE_SOURCE,
                torch_version=ver_216,
            )
            self.assertEqual(post_report["status"], "CLEAN", f"Expected CLEAN for {ver_216}")
            self.assertEqual(post_report["total_findings"], 0)

        # 3. Core guards MPS001..MPS005 remain unconditionally active even on PyTorch 2.16+
        core_216 = audit_pytorch_mps_traps(
            source_code=_UNCONDITIONAL_CORE_TRAPS_SOURCE,
            torch_version="2.16.0",
        )
        self.assertEqual(core_216["status"], "FAIL")
        self.assertTrue(
            {"MPS001", "MPS002", "MPS003", "MPS004", "MPS005"}.issubset(
                set(core_216["counts_by_rule"].keys())
            )
        )


@unittest.skipUnless(_HAS_TORCH, "PyTorch required for mocked runtime guard tests")
class TestRuntimeGuardVersionMocking(unittest.TestCase):
    """Verify `guard_mps_runtime` & `audit_pytorch_mps_traps` honor mocked `torch.__version__`."""

    def test_runtime_guard_version_mock_switches_2_16_gates_while_keeping_core_guards(self) -> None:
        class GatedOpsModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lstm = nn.LSTM(8, 8, batch_first=True)

            def forward(
                self,
                x4: torch.Tensor,
                qkv: torch.Tensor,
                seq: torch.Tensor,
                vec3: torch.Tensor,
            ) -> torch.Tensor:
                _ = F.scaled_dot_product_attention(qkv, qkv, qkv)
                _ = torch.fft.rfft2(x4.detach())
                _ = F.layer_norm(seq, (8,))
                _ = self.lstm(seq.detach())
                up = F.interpolate(x4, scale_factor=2.0, mode="bilinear", align_corners=False)
                # Stride=2 max_pool2d must not emit MPS008; stride=1 must emit MPS008 on < 2.16
                _ = F.max_pool2d(up.detach(), kernel_size=2, stride=2)
                pooled = F.max_pool2d(up, kernel_size=3, stride=1, padding=1)
                idx = torch.tensor([0, 1, 0, 1], dtype=torch.long)
                src = torch.ones(4, dtype=torch.float32)
                _ = torch.zeros(2, dtype=torch.float32).scatter_reduce(0, idx, src, reduce="sum")
                _ = torch.linalg.cross(vec3, vec3)
                _ = vec3.norm()
                _ = vec3.std()
                _ = vec3.var()
                return pooled

        model = GatedOpsModule().eval()
        x4 = torch.randn(1, 4, 8, 8, requires_grad=True)
        qkv = torch.randn(1, 2, 8, 8)
        seq = torch.randn(1, 4, 8, requires_grad=True)
        # 25 * 3 = 75 elements (> mocked 64-element 32-bit threshold below)
        vec3 = torch.randn(25, 3)

        prev_det = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            with patch.object(rg_mod, "_MPS_32BIT_INDEX_LIMIT", 64):
                # 1. Mocked PyTorch < 2.16 ("2.7.1"): MPS006..MPS010 all fire
                with patch.object(torch, "__version__", "2.7.1"):
                    with guard_mps_runtime(model, fail_closed=False) as g_old:
                        _ = model(x4, qkv, seq, vec3)
                    old_summary = g_old.summary()
                    self.assertEqual(old_summary["status"], "PASS_WITH_WARNINGS")
                    self.assertEqual(
                        set(old_summary["counts_by_rule"].keys()),
                        {"MPS006", "MPS007", "MPS008", "MPS009", "MPS010"},
                    )
                    ast_old = audit_pytorch_mps_traps(source_code=_PRE_2_16_SAMPLE_SOURCE)
                    self.assertEqual(
                        set(ast_old["counts_by_rule"].keys()),
                        {"MPS006", "MPS007", "MPS008", "MPS009", "MPS010"},
                    )

                # 2. Mocked PyTorch >= 2.16 ("2.16.0" and "2.16.0rc1"): MPS006..MPS010 all suppressed
                for mocked_ver in ("2.16.0", "2.16.0rc1"):
                    with patch.object(torch, "__version__", mocked_ver):
                        with guard_mps_runtime(model, fail_closed=False) as g_new:
                            _ = model(x4, qkv, seq, vec3)
                        new_summary = g_new.summary()
                        self.assertEqual(new_summary["status"], "CLEAN")
                        self.assertEqual(new_summary["total_findings"], 0)

                        ast_new = audit_pytorch_mps_traps(source_code=_PRE_2_16_SAMPLE_SOURCE)
                        self.assertEqual(ast_new["status"], "CLEAN")
                        self.assertEqual(ast_new["total_findings"], 0)
        finally:
            torch.use_deterministic_algorithms(prev_det)

        # 3. Verify MPS001 fail-closed & auto_fix_contiguous=True + MPS002/004/005 stay active on 2.16.0
        class CoreHazardModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.bank = nn.Parameter(torch.randn(16, 5, 3, 3))
                self.gn = nn.GroupNorm(4, 16)

            def forward(self, inp: torch.Tensor) -> torch.Tensor:
                h = F.conv2d(inp, self.bank[:, 1:], padding=1)
                h = self.gn(h.to(memory_format=torch.channels_last))
                _ = h[0, 0, 0, 0].item()
                return h.double().float()

        hazard_model = CoreHazardModel().eval()
        inp = torch.randn(1, 4, 8, 8)
        with patch.object(torch, "__version__", "2.16.0"):
            with self.assertRaises(MpsRuntimeTrapError) as ctx:
                with guard_mps_runtime(hazard_model):
                    _ = hazard_model(inp)
            self.assertEqual(ctx.exception.finding.rule_id, "MPS001")

            with guard_mps_runtime(
                hazard_model,
                fail_closed=False,
                auto_fix_contiguous=True,
            ) as g_core:
                healed = hazard_model(inp)
            core_summary = g_core.summary()
            self.assertEqual(core_summary["auto_fixes_applied"], 1)
            self.assertEqual(
                set(core_summary["counts_by_rule"].keys()),
                {"MPS001", "MPS002", "MPS004", "MPS005"},
            )
            self.assertEqual(tuple(healed.shape), (1, 16, 8, 8))

    def test_coreml_export_helper_prefers_torch_export_without_removed_torch_jit(self) -> None:
        from apple_silicon_accel_mcp.ane_inspector import _export_pytorch_for_coreml

        class TinyBC1S(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Conv2d(4, 8, kernel_size=1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.proj(x)

        mod = TinyBC1S().eval()
        sample = (torch.randn(1, 4, 1, 16, dtype=torch.float32),)
        exported = _export_pytorch_for_coreml(torch, mod, sample)
        self.assertTrue(hasattr(exported, "graph_module"))

    def test_hardware_smoke_gate_skips_virtualized_paravirtual_mps_runner(self) -> None:
        smoke_case = TestMps216HardwareGuardSmoke(
            "test_mps_max_pool2d_stride1_propagates_nan_in_torch_2_16_plus"
        )
        with (
            patch.object(torch, "__version__", "2.16.0"),
            patch.object(torch.backends.mps, "is_available", return_value=True),
            patch.object(
                torch.backends.mps,
                "get_name",
                return_value="Apple Paravirtual device",
                create=True,
            ),
        ):
            with self.assertRaises(unittest.SkipTest) as skip_ctx:
                smoke_case._require_mps_and_torch_2_16()
            self.assertIn("Paravirtual", str(skip_ctx.exception))


@unittest.skipUnless(_HAS_TORCH, "PyTorch required for MPS 2.16+ hardware smoke tests")
class TestMps216HardwareGuardSmoke(unittest.TestCase):
    """Live MPS hardware verification for PyTorch 2.16+ bug fixes (skips if MPS or 2.16+ absent)."""

    def _require_mps_and_torch_2_16(self) -> None:
        if _parse_torch_version(getattr(torch, "__version__", "")) < (2, 16):
            self.skipTest(
                f"Requires PyTorch >= 2.16 for fixed MPS kernels (found {torch.__version__})."
            )
        if not torch.backends.mps.is_available():
            self.skipTest(
                "MPS IOAccelerator unavailable in current process (Seatbelt sandbox or non-Mac CI)."
            )
        get_name_fn = getattr(torch.backends.mps, "get_name", None)
        mps_device_name = str(get_name_fn()) if callable(get_name_fn) else ""
        if "paravirtual" in mps_device_name.lower():
            self.skipTest(
                f"Physical Apple Silicon GPU (MTLGPUFamilyApple7+ / M1-M5) required for native "
                f"Metal 2.16 pooling & atomic<float> deterministic backward smoke checks; "
                f"skipping on virtualized runner GPU '{mps_device_name}'."
            )

    def test_mps_max_pool2d_stride1_propagates_nan_in_torch_2_16_plus(self) -> None:
        self._require_mps_and_torch_2_16()

        x_cpu = torch.ones((1, 2, 4, 4), dtype=torch.float32)
        x_cpu[0, 0, 1, 1] = float("nan")
        ref_cpu = F.max_pool2d(x_cpu, kernel_size=3, stride=1, padding=1)
        self.assertTrue(bool(torch.isnan(ref_cpu[0, 0]).any().item()))

        x_mps = x_cpu.to("mps")
        with guard_mps_runtime(fail_closed=True) as guard:
            out_mps = F.max_pool2d(x_mps, kernel_size=3, stride=1, padding=1)
            torch.mps.synchronize()

        out_mps_cpu = out_mps.cpu()
        self.assertEqual(guard.summary()["status"], "CLEAN")
        self.assertTrue(bool(torch.isnan(out_mps_cpu[0, 0]).any().item()))
        self.assertTrue(torch.equal(torch.isnan(out_mps_cpu), torch.isnan(ref_cpu)))

    def test_mps_deterministic_interpolate_and_pool_backward_in_torch_2_16_plus(self) -> None:
        self._require_mps_and_torch_2_16()

        prev_det = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            torch.manual_seed(2026)
            base_cpu = torch.randn((1, 4, 8, 8), dtype=torch.float32)

            x_cpu = base_cpu.clone().requires_grad_(True)
            up_cpu = F.interpolate(x_cpu, scale_factor=2.0, mode="bilinear", align_corners=False)
            pool_cpu = F.avg_pool2d(
                F.max_pool2d(up_cpu, kernel_size=2, stride=2),
                kernel_size=3,
                stride=1,
                padding=1,
            )
            pool_cpu.sum().backward()
            assert x_cpu.grad is not None

            grads_mps = []
            for _ in range(2):
                x_mps = base_cpu.to("mps").detach().requires_grad_(True)
                with guard_mps_runtime(fail_closed=True) as guard:
                    up_mps = F.interpolate(
                        x_mps, scale_factor=2.0, mode="bilinear", align_corners=False
                    )
                    pool_mps = F.avg_pool2d(
                        F.max_pool2d(up_mps, kernel_size=2, stride=2),
                        kernel_size=3,
                        stride=1,
                        padding=1,
                    )
                    pool_mps.sum().backward()
                    torch.mps.synchronize()
                self.assertEqual(guard.summary()["status"], "CLEAN")
                assert x_mps.grad is not None
                grad_c = x_mps.grad.detach().cpu()
                self.assertTrue(bool(torch.isfinite(grad_c).all().item()))
                grads_mps.append(grad_c)

            self.assertTrue(torch.equal(grads_mps[0], grads_mps[1]))
            self.assertTrue(torch.allclose(grads_mps[0], x_cpu.grad, atol=1e-4, rtol=1e-4))
        finally:
            torch.use_deterministic_algorithms(prev_det)


if __name__ == "__main__":
    unittest.main()
