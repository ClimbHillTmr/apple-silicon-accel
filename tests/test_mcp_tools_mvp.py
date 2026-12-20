"""Unit & integration tests for all 6 FastMCP server tools and unified-memory bandwidth gates."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from apple_silicon_accel_mcp import server
from apple_silicon_accel_mcp.hardware import (
    classify_memory_bandwidth_tier,
    compute_slc_micro_batch,
    evaluate_coexecution_bandwidth_gate,
    lookup_chip_roofline_spec,
)
from apple_silicon_accel_mcp.roofline_bench import compute_roofline_metrics


class TestFastMcpToolsMvp(unittest.TestCase):
    """Verify the 6 deterministic Apple Silicon acceleration MCP tools."""

    def test_server_exposes_all_six_core_tools(self) -> None:
        expected = (
            "probe_silicon_roofline",
            "audit_pytorch_mps_traps",
            "verify_numerical_parity",
            "benchmark_roofline",
            "profile_ane_placement",
            "bench_custom_metal_kernel",
        )
        self.assertEqual(server.CORE_TOOL_NAMES, expected)
        for name in expected:
            fn = getattr(server, name)
            self.assertTrue(callable(fn), f"Tool {name} must be callable")

    def test_tool1_probe_silicon_roofline_and_coexecution_bandwidth_gate(self) -> None:
        probe = server.probe_silicon_roofline(working_set_mib_per_sample=12.5, micro_batch_size=2)
        self.assertIn("platform", probe)
        self.assertIn("accelerators", probe)
        self.assertIn("unified_memory_roofline", probe)
        self.assertIn("thermal", probe)
        self.assertIn("slc_batch_recommendation", probe)
        self.assertIn("coexecution_gate", probe)
        self.assertGreater(probe["unified_memory_roofline"]["peak_bandwidth_gbps"], 0.0)
        self.assertGreaterEqual(probe["slc_batch_recommendation"]["recommended_batch_size"], 1)

        # Verify bandwidth tier classification
        self.assertEqual(classify_memory_bandwidth_tier(120.0), "base_shared_bus")
        self.assertEqual(classify_memory_bandwidth_tier(273.0), "pro_dual_channel")
        self.assertEqual(classify_memory_bandwidth_tier(546.0), "max_ultra_wide_bus")

        # 1. Base M4 (120 GB/s, 12 MiB SLC): 25 MiB 512x512 UNet spills 6 MiB budget -> Pure-4D ANE
        m4_air = lookup_chip_roofline_spec("Apple M4", gpu_cores=10)
        self.assertEqual(m4_air.metal_family, "Apple9")
        self.assertEqual(m4_air.memory_bandwidth_gbps, 120.0)
        gate_m4_512 = evaluate_coexecution_bandwidth_gate(m4_air, working_set_mib=25.0)
        self.assertEqual(gate_m4_512["recommended_dispatch"], "pure_ane_cpu_and_ne")
        self.assertEqual(gate_m4_512["contention_risk"], "HIGH")
        self.assertTrue(gate_m4_512["spills_slc_half_budget"])

        # 2. Base M4 (120 GB/s, 12 MiB SLC): 3.0 MiB 128x128 fits inside 6 MiB budget -> ETA-Gated ANE+GPU
        gate_m4_128 = evaluate_coexecution_bandwidth_gate(m4_air, working_set_mib=3.0)
        self.assertEqual(gate_m4_128["recommended_dispatch"], "eta_gated_ane_plus_gpu")
        self.assertEqual(gate_m4_128["contention_risk"], "LOW")
        self.assertFalse(gate_m4_128["spills_slc_half_budget"])

        # 3. M4 Max (546 GB/s, 48 MiB SLC): 30 MiB spills 24 MiB half-budget, wide bus -> ETA-Gated ANE+GPU
        m4_max_40 = lookup_chip_roofline_spec("Apple M4 Max", gpu_cores=40)
        gate_m4_max = evaluate_coexecution_bandwidth_gate(m4_max_40, working_set_mib=30.0)
        self.assertEqual(gate_m4_max["recommended_dispatch"], "eta_gated_ane_plus_gpu")
        self.assertEqual(gate_m4_max["contention_risk"], "MODERATE")

        # 4. M5 Ultra (Apple10 Neural Accelerators) -> M5 GPU Neural Accelerators
        m5_ultra = lookup_chip_roofline_spec("Apple M5 Ultra", gpu_cores=80)
        self.assertTrue(m5_ultra.has_gpu_neural_accelerators)
        gate_m5 = evaluate_coexecution_bandwidth_gate(m5_ultra, working_set_mib=64.0)
        self.assertEqual(gate_m5["recommended_dispatch"], "m5_gpu_neural_accelerators")

        # Verify SLC micro-batch clamping math
        batch_m4 = compute_slc_micro_batch(slc_mib=12.0, working_set_mib_per_sample=2.8)
        self.assertEqual(batch_m4["recommended_batch_size"], 2)  # floor(6.0 / 2.8) == 2

        # Verify CLI --dump-probe outputs valid JSON
        buf = io.StringIO()
        with redirect_stdout(buf):
            server.main(["--dump-probe"])
        parsed = json.loads(buf.getvalue())
        self.assertIn("chip_spec", parsed)
        self.assertIn("bandwidth_tier", parsed["unified_memory_roofline"])

    def test_tool2_audit_pytorch_mps_traps_rules(self) -> None:
        sample_code = """
import numpy as np
import torch
import torch.nn as nn

class SlowUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(24, 48, 3, padding=1)
        self.norm = nn.GroupNorm(8, 48)
        self.film = nn.Linear(128, 96)

    def run_loop(self, x):
        x = x.to(memory_format=torch.channels_last)
        arr = np.zeros((4, 4), dtype=np.float64)
        losses = []
        for _ in range(4):
            with torch.autocast("mps", dtype=torch.bfloat16):
                y = self.norm(self.conv(x))
            losses.append(y.mean().item())
        return losses, arr
"""
        report = server.audit_pytorch_mps_traps(
            source_code=sample_code,
            working_set_mib_per_sample=3.0,
            estimated_slc_mib=12.0,
        )
        rules = set(report["counts_by_rule"].keys())
        self.assertIn("MPS002", rules)  # GroupNorm + channels_last
        self.assertIn("MPS003", rules)  # autocast("mps", dtype=torch.bfloat16)
        self.assertIn("MPS004", rules)  # .item() inside loop
        self.assertIn("MPS005", rules)  # np.float64
        self.assertIn("SIMD001", rules)  # 24, 48, 96 not divisible by 32
        self.assertIn("ANE001", rules)  # Linear inside Conv2d class
        self.assertEqual(report["slc_batch_recommendation"]["recommended_batch_size"], 2)

    def test_tool3_verify_numerical_parity_dual_entrypoint_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "runners.py"
            script.write_text(
                "import numpy as np\n"
                "def ref_fn(x):\n"
                "    return np.tanh(x).astype(np.float32)\n"
                "def good_cand(x):\n"
                "    return (np.tanh(x) + 1e-5).astype(np.float32)\n"
                "def bad_nan_cand(x):\n"
                "    out = np.tanh(x).astype(np.float32)\n"
                "    out.flat[0] = np.nan\n"
                "    return out\n",
                encoding="utf-8",
            )

            ok = server.verify_numerical_parity(
                script_path=str(script),
                reference_entrypoint="ref_fn",
                candidate_entrypoint="good_cand",
                input_shapes=[[2, 8, 16, 16]],
                rmse_tol=1e-3,
                max_abs_tol=1e-3,
            )
            self.assertEqual(ok["status"], "PASS")
            self.assertTrue(ok["passed"])

            nan_fail = server.verify_numerical_parity(
                script_path=str(script),
                reference_entrypoint="ref_fn",
                candidate_entrypoint="bad_nan_cand",
                input_shapes=[[2, 8, 16, 16]],
            )
            self.assertEqual(nan_fail["status"], "FAIL")
            self.assertFalse(nan_fail["passed"])
            self.assertIn("NaN/Inf", nan_fail["reason"])

    def test_tool4_benchmark_roofline_cpu_and_math(self) -> None:
        metrics = compute_roofline_metrics(
            latencies_ms=[10.0, 10.2, 9.8, 10.0, 10.5],
            flops_per_call=1.0e10,  # 10 GFLOPs -> 1.0 TFLOP/s at 10 ms
            bytes_transferred_per_call=1.0e9,  # 1 GB -> 100 GB/s at 10 ms (AI = 10 FLOP/B)
            peak_tflops=8.52,
            peak_bandwidth_gbps=120.0,
            baseline_cpu_median_ms=40.0,
        )
        self.assertAlmostEqual(metrics["achieved_tflops"], 1.0, places=3)
        self.assertAlmostEqual(metrics["achieved_bandwidth_gbps"], 100.0, places=2)
        self.assertEqual(metrics["bottleneck_regime"], "memory_bandwidth_bound")
        self.assertAlmostEqual(metrics["speedup_vs_cpu"], 4.0, places=2)

        bench = server.benchmark_roofline(
            backends=["cpu_fp32"],
            preset="matmul",
            matrix_dim=128,
            warmup_iters=1,
            bench_iters=3,
        )
        self.assertEqual(bench["results"]["cpu_fp32"]["status"], "OK")
        self.assertGreater(bench["results"]["cpu_fp32"]["median_latency_ms"], 0.0)

    def test_tool5_profile_ane_placement_static_and_coexec_recommendations(self) -> None:
        unready_code = """
import torch
import torch.nn as nn

class SpectralDynamicBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(64, 64)

    def forward(self, x):
        idx = torch.nonzero(x > 0)
        spec = torch.fft.rfft2(x.to(torch.float64))
        return self.proj(x), idx, spec
"""
        res = server.profile_ane_placement(
            source_code=unready_code,
            input_shape=[1, 64, 250],  # 3D rank + non-multiple-of-16 spatial
            chip_brand="Apple M4",
        )
        self.assertEqual(res["status"], "STATIC_ONLY")
        sr = res["static_readiness"]
        self.assertFalse(sr["ane_static_ready"])
        blocker_ops = {b["op"] for b in sr["blockers"]}
        self.assertIn("nonzero", blocker_ops)
        self.assertIn("rfft2", blocker_ops)
        self.assertIn("float64", blocker_ops)
        self.assertEqual(sr["op_counts"]["linear_total"], 1)
        self.assertIn("coexecution_recommendation", res)

        unet_4d_code = """
import torch
import torch.nn as nn

class Pure4DUNetCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(24, 48, kernel_size=3, padding=1)
        self.c2 = nn.Conv2d(48, 48, kernel_size=3, padding=1)
        self.c3 = nn.Conv2d(48, 96, kernel_size=3, padding=1)
        self.c4 = nn.Conv2d(96, 1, kernel_size=1)

    def forward(self, x, mask):
        h = self.c4(self.c3(self.c2(self.c1(x))))
        return torch.where(mask, h, torch.zeros_like(h))
"""
        # At 512x512 B=2 on Base M4 (120 GB/s), estimated working set >> 6 MiB -> pure_ane_cpu_and_ne
        m4_512_res = server.profile_ane_placement(
            source_code=unet_4d_code,
            input_shape=[2, 24, 512, 512],
            chip_brand="Apple M4",
        )
        self.assertTrue(m4_512_res["static_readiness"]["ane_static_ready"])
        self.assertEqual(
            m4_512_res["coexecution_recommendation"]["recommended_dispatch"],
            "pure_ane_cpu_and_ne",
        )
        self.assertEqual(m4_512_res["coexecution_recommendation"]["contention_risk"], "HIGH")

        # Same 512x512 B=2 on M4 Max (546 GB/s) -> eta_gated_ane_plus_gpu
        m4_max_512_res = server.profile_ane_placement(
            source_code=unet_4d_code,
            input_shape=[2, 24, 512, 512],
            chip_brand="Apple M4 Max",
        )
        self.assertEqual(
            m4_max_512_res["coexecution_recommendation"]["recommended_dispatch"],
            "eta_gated_ane_plus_gpu",
        )

        # Small 64x64 B=2 on Base M4 (120 GB/s) fits inside 6 MiB SLC -> eta_gated_ane_plus_gpu
        m4_64_res = server.profile_ane_placement(
            source_code=unet_4d_code,
            input_shape=[2, 24, 64, 64],
            chip_brand="Apple M4",
        )
        self.assertEqual(
            m4_64_res["coexecution_recommendation"]["recommended_dispatch"],
            "eta_gated_ane_plus_gpu",
        )

    def test_tool6_bench_custom_metal_kernel_validation_and_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            server.bench_custom_metal_kernel(
                kernel_name="invalid-name!",
                msl_source="",
                input_names=["x"],
                output_names=["out"],
                input_shapes=[[16]],
                output_shapes=[[16]],
                reference_code="def reference(x): return x",
            )

        res = server.bench_custom_metal_kernel(
            kernel_name="fused_silu_test",
            msl_source=(
                "uint i = thread_position_in_grid.x;\n"
                "T v = x[i];\n"
                "out[i] = v / (T(1.0f) + metal::exp(-float(v)));\n"
            ),
            input_names=["x"],
            output_names=["out"],
            input_shapes=[[1024]],
            output_shapes=[[1024]],
            reference_code="def reference(x):\n    return x / (1.0 + mx.exp(-x))\n",
            warmup_iters=1,
            bench_iters=3,
        )
        # Either PASS (in user-space macOS with MLX + Metal) or BLOCKED (in Seatbelt sandbox / non-MLX CI)
        self.assertIn(res["status"], {"PASS", "BLOCKED"})
        self.assertTrue(res["fail_closed"])
        if res["status"] == "PASS":
            self.assertTrue(res["passed"])
            self.assertGreater(res["effective_bandwidth_gbps"], 0.0)
        else:
            self.assertFalse(res["passed"])


if __name__ == "__main__":
    unittest.main()
