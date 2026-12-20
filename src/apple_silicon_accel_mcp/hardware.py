"""Apple Silicon hardware Roofline probe, SLC cache estimator, bandwidth contention gate, and thermal sensor."""

from __future__ import annotations

import ctypes
import ctypes.util
import math
import platform
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ChipRooflineSpec:
    """Reference Roofline parameters for an Apple Silicon chip family/tier."""

    family: str  # M1, M2, M3, M4, M5
    tier: str  # Base, Pro, Max, Ultra
    metal_family: str  # Apple7, Apple8, Apple9, Apple10
    memory_bandwidth_gbps: float
    estimated_slc_mib: float
    fp32_tflops_per_gpu_core: float
    fp16_tflops_per_gpu_core: float
    ane_cores: int
    ane_fp16_tflops: float
    has_gpu_neural_accelerators: bool


# Calibrated architectural table across M1 (Apple7) through M5 (Apple10).
# M5 (Apple10) includes per-core GPU Neural Accelerators (~3.5x tensor throughput).
_CHIP_SPECS: dict[tuple[str, str], ChipRooflineSpec] = {
    ("M1", "Base"): ChipRooflineSpec("M1", "Base", "Apple7", 68.25, 8.0, 0.325, 0.65, 16, 5.5, False),
    ("M1", "Pro"): ChipRooflineSpec("M1", "Pro", "Apple7", 204.8, 24.0, 0.325, 0.65, 16, 5.5, False),
    ("M1", "Max"): ChipRooflineSpec("M1", "Max", "Apple7", 409.6, 48.0, 0.325, 0.65, 16, 5.5, False),
    ("M1", "Ultra"): ChipRooflineSpec("M1", "Ultra", "Apple7", 819.2, 96.0, 0.325, 0.65, 32, 11.0, False),
    ("M2", "Base"): ChipRooflineSpec("M2", "Base", "Apple8", 102.4, 8.0, 0.355, 0.71, 16, 7.9, False),
    ("M2", "Pro"): ChipRooflineSpec("M2", "Pro", "Apple8", 204.8, 24.0, 0.355, 0.71, 16, 7.9, False),
    ("M2", "Max"): ChipRooflineSpec("M2", "Max", "Apple8", 409.6, 48.0, 0.355, 0.71, 16, 7.9, False),
    ("M2", "Ultra"): ChipRooflineSpec("M2", "Ultra", "Apple8", 819.2, 96.0, 0.355, 0.71, 32, 15.8, False),
    ("M3", "Base"): ChipRooflineSpec("M3", "Base", "Apple9", 102.4, 8.0, 0.405, 0.81, 16, 9.0, False),
    ("M3", "Pro"): ChipRooflineSpec("M3", "Pro", "Apple9", 153.6, 24.0, 0.405, 0.81, 16, 9.0, False),
    ("M3", "Max"): ChipRooflineSpec("M3", "Max", "Apple9", 409.6, 48.0, 0.405, 0.81, 16, 9.0, False),
    ("M3", "Ultra"): ChipRooflineSpec("M3", "Ultra", "Apple9", 819.2, 96.0, 0.405, 0.81, 32, 18.0, False),
    ("M4", "Base"): ChipRooflineSpec("M4", "Base", "Apple9", 120.0, 12.0, 0.426, 0.852, 16, 19.0, False),
    ("M4", "Pro"): ChipRooflineSpec("M4", "Pro", "Apple9", 273.0, 32.0, 0.435, 0.870, 16, 19.0, False),
    ("M4", "Max"): ChipRooflineSpec("M4", "Max", "Apple9", 546.0, 48.0, 0.435, 0.870, 16, 19.0, False),
    ("M4", "Ultra"): ChipRooflineSpec("M4", "Ultra", "Apple9", 1092.0, 96.0, 0.435, 0.870, 32, 38.0, False),
    ("M5", "Base"): ChipRooflineSpec("M5", "Base", "Apple10", 153.6, 16.0, 0.480, 3.20, 16, 24.0, True),
    ("M5", "Pro"): ChipRooflineSpec("M5", "Pro", "Apple10", 307.2, 36.0, 0.490, 3.30, 16, 24.0, True),
    ("M5", "Max"): ChipRooflineSpec("M5", "Max", "Apple10", 614.4, 48.0, 0.490, 3.30, 16, 24.0, True),
    ("M5", "Ultra"): ChipRooflineSpec("M5", "Ultra", "Apple10", 1228.8, 96.0, 0.490, 3.30, 32, 48.0, True),
}

_THERMAL_STATE_LABELS: dict[int, str] = {
    0: "nominal",
    1: "fair",
    2: "serious",
    3: "critical",
}

# Dual-engine (16-Core ANE + Metal GPU) co-execution unified memory bandwidth floor in GB/s.
# Below 200 GB/s (M1-M4 Base, M3 Pro 153.6 GB/s), out-of-SLC workloads suffer ~30%-40% ANE
# DRAM bus contention when Metal GPU runs concurrently.
DUAL_ENGINE_BANDWIDTH_FLOOR_GBPS: float = 200.0

# Known fanless MacBook Air hardware model identifiers across M1..M5 generations.
_FANLESS_MAC_MODELS: set[str] = {
    "MacBookAir10,1",  # M1 Air
    "Mac14,2",  # M2 Air 13"
    "Mac14,15",  # M2 Air 15"
    "Mac15,12",  # M3 Air 13"
    "Mac15,13",  # M3 Air 15"
    "Mac16,12",  # M4 Air 13"
    "Mac16,13",  # M4 Air 15"
}


def _run_cmd(args: list[str], timeout: float = 3.0) -> str:
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except Exception:
        return ""


def _sysctl_str(key: str) -> str:
    return _run_cmd(["sysctl", "-n", key])


def _sysctl_int(key: str, default: int = 0) -> int:
    raw = _sysctl_str(key)
    try:
        return int(raw)
    except ValueError:
        return default


def parse_apple_chip_brand(brand: str) -> tuple[str, str]:
    """Parse 'Apple M4 Max' -> ('M4', 'Max'), defaulting unknown M-chips safely."""
    match = re.search(r"\b(M[1-9])\s*(Pro|Max|Ultra)?\b", brand, flags=re.IGNORECASE)
    if not match:
        return ("M4", "Base")
    family = match.group(1).upper()
    tier = (match.group(2) or "Base").capitalize()
    return (family, tier)


def lookup_chip_roofline_spec(brand: str, gpu_cores: int | None = None) -> ChipRooflineSpec:
    """Lookup Roofline spec for an Apple Silicon brand string, adjusting M3/M4 Max 32-core tier."""
    family, tier = parse_apple_chip_brand(brand)
    spec = _CHIP_SPECS.get((family, tier), _CHIP_SPECS[("M4", "Base")])
    # Handle 32-core M4 Max (410 GB/s) vs 40-core M4 Max (546 GB/s), and 30-core M3 Max (307 GB/s)
    if family == "M4" and tier == "Max" and gpu_cores is not None and gpu_cores <= 32:
        return ChipRooflineSpec(
            spec.family,
            spec.tier,
            spec.metal_family,
            410.0,
            spec.estimated_slc_mib,
            spec.fp32_tflops_per_gpu_core,
            spec.fp16_tflops_per_gpu_core,
            spec.ane_cores,
            spec.ane_fp16_tflops,
            spec.has_gpu_neural_accelerators,
        )
    if family == "M3" and tier == "Max" and gpu_cores is not None and gpu_cores <= 30:
        return ChipRooflineSpec(
            spec.family,
            spec.tier,
            spec.metal_family,
            307.2,
            spec.estimated_slc_mib,
            spec.fp32_tflops_per_gpu_core,
            spec.fp16_tflops_per_gpu_core,
            spec.ane_cores,
            spec.ane_fp16_tflops,
            spec.has_gpu_neural_accelerators,
        )
    return spec


def classify_memory_bandwidth_tier(bandwidth_gbps: float) -> str:
    """Classify unified memory bus into base (<200 GB/s), pro (200-399 GB/s), or max/ultra (>=400 GB/s)."""
    if bandwidth_gbps < DUAL_ENGINE_BANDWIDTH_FLOOR_GBPS:
        return "base_shared_bus"
    if bandwidth_gbps < 400.0:
        return "pro_dual_channel"
    return "max_ultra_wide_bus"


def evaluate_coexecution_bandwidth_gate(
    spec: ChipRooflineSpec,
    working_set_mib: float,
    *,
    slc_occupancy_threshold: float = 0.5,
    dual_engine_bandwidth_floor_gbps: float = DUAL_ENGINE_BANDWIDTH_FLOOR_GBPS,
) -> dict[str, Any]:
    """Decide Pure-4D ANE (`CPU_AND_NE`) vs. ETA-Gated `ANE + Metal GPU` vs. M5 GPU Neural Accelerators.

    Codifies the Unified-Memory SLC & DRAM Contention Law measured on M4 (`120 GB/s`, `12 MiB` SLC):
    when active FP16 feature maps exceed `0.5 * SLC` on a `< 200 GB/s` base memory bus, waking the
    Metal GPU concurrently thrashes SLC and slows ANE packets by ~41% (`1,367 ms -> 1,925 ms/pkt`),
    making dedicated Pure-4D 16-Core ANE (`CPU_AND_NE`) strictly faster and ~3x more energy-efficient.
    """
    if working_set_mib <= 0:
        raise ValueError("working_set_mib must be > 0")

    slc_budget_mib = round(spec.estimated_slc_mib * slc_occupancy_threshold, 3)
    spills_slc = working_set_mib > slc_budget_mib
    bw_gbps = spec.memory_bandwidth_gbps
    bw_tier = classify_memory_bandwidth_tier(bw_gbps)
    is_shared_base_bus = bw_gbps < dual_engine_bandwidth_floor_gbps

    if spec.has_gpu_neural_accelerators:
        dispatch = "m5_gpu_neural_accelerators"
        risk = "LOW"
        slowdown_pct = 0.0
        rationale = (
            f"{spec.family} {spec.tier} ({spec.metal_family}) embeds Neural Accelerators inside each GPU core; "
            "prioritize in-place MLX mx.compile / Metal 4 tensor fusion on GPU before bridging across Core ML ANE."
        )
    elif spills_slc and is_shared_base_bus:
        dispatch = "pure_ane_cpu_and_ne"
        risk = "HIGH"
        slowdown_pct = 41.0
        rationale = (
            f"Active working set ({working_set_mib:.2f} MiB) exceeds 0.5x SLC budget ({slc_budget_mib:.2f} MiB) "
            f"on a {bw_gbps:.1f} GB/s base unified memory bus (< {dual_engine_bandwidth_floor_gbps:.0f} GB/s). "
            "Concurrent Metal GPU execution thrashes SLC and steals ~30%-40% DRAM bandwidth (~41% ANE packet "
            "slowdown measured on M4). Route 100% of static inference to Pure-4D Core ML ANE (`CPU_AND_NE`)."
        )
    else:
        dispatch = "eta_gated_ane_plus_gpu"
        risk = "LOW" if not spills_slc else "MODERATE"
        slowdown_pct = 0.0 if not spills_slc else 12.0
        if not spills_slc:
            rationale = (
                f"Active working set ({working_set_mib:.2f} MiB) fits within 0.5x SLC budget ({slc_budget_mib:.2f} MiB); "
                "SLC absorbs intra-step activations without main DRAM thrashing. Safe to co-execute 16-Core ANE + MLX GPU "
                "with an ETA Straggler Guard."
            )
        else:
            rationale = (
                f"High-bandwidth {spec.family} {spec.tier} bus ({bw_gbps:.1f} GB/s >= {dual_engine_bandwidth_floor_gbps:.0f} GB/s) "
                f"sustains out-of-SLC ({working_set_mib:.2f} MiB) concurrent 16-Core ANE + MLX GPU execution when paired "
                "with an ETA Straggler Guard."
            )

    return {
        "recommended_dispatch": dispatch,
        "contention_risk": risk,
        "spills_slc_half_budget": spills_slc,
        "working_set_mib": round(working_set_mib, 3),
        "slc_half_budget_mib": slc_budget_mib,
        "estimated_slc_mib": spec.estimated_slc_mib,
        "memory_bandwidth_gbps": bw_gbps,
        "bandwidth_tier": bw_tier,
        "dual_engine_bandwidth_floor_gbps": dual_engine_bandwidth_floor_gbps,
        "estimated_ane_coexec_slowdown_pct": slowdown_pct,
        "rationale": rationale,
    }


def query_macos_thermal_state() -> dict[str, Any]:
    """Read NSProcessInfo.processInfo.thermalState directly via libobjc."""
    if sys.platform != "darwin":
        return {"state_code": -1, "state_label": "unsupported_os", "is_throttling": False}
    try:
        objc_path = ctypes.util.find_library("objc")
        if not objc_path:
            return {"state_code": -1, "state_label": "unavailable", "is_throttling": False}
        objc = ctypes.cdll.LoadLibrary(objc_path)
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]

        msg_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        msg_long = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )

        cls = objc.objc_getClass(b"NSProcessInfo")
        if not cls:
            return {"state_code": -1, "state_label": "unavailable", "is_throttling": False}
        proc_info = msg_ptr(cls, objc.sel_registerName(b"processInfo"))
        code = int(msg_long(proc_info, objc.sel_registerName(b"thermalState")))
        label = _THERMAL_STATE_LABELS.get(code, f"unknown({code})")
        return {
            "state_code": code,
            "state_label": label,
            "is_throttling": code >= 2,
        }
    except Exception as exc:
        return {
            "state_code": -1,
            "state_label": f"probe_error: {exc}",
            "is_throttling": False,
        }


def _probe_gpu_cores_and_agx() -> dict[str, Any]:
    """Query GPU core count and AGXAccelerator presence via ioreg (fast) or system_profiler."""
    if sys.platform != "darwin":
        return {"gpu_cores": 0, "agx_class": None, "ioreg_visible": False}

    ioreg_out = _run_cmd(["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"], timeout=2.5)
    gpu_cores = 0
    agx_class: str | None = None
    if ioreg_out:
        m_cores = re.search(r'"gpu-core-count"\s*=\s*(\d+)', ioreg_out)
        if m_cores:
            gpu_cores = int(m_cores.group(1))
        m_cls = re.search(r'"IOClass"\s*=\s*"([^"]+)"', ioreg_out)
        if m_cls:
            agx_class = m_cls.group(1)

    if gpu_cores == 0:
        sp_out = _run_cmd(["system_profiler", "SPDisplaysDataType"], timeout=4.0)
        m_sp = re.search(r"Total Number of Cores:\s*(\d+)", sp_out)
        if m_sp:
            gpu_cores = int(m_sp.group(1))

    return {
        "gpu_cores": gpu_cores,
        "agx_class": agx_class,
        "ioreg_visible": bool(ioreg_out),
    }


def _probe_backends_safely() -> dict[str, Any]:
    """Probe PyTorch MPS, MLX (in subprocess to survive Seatbelt abort), and Core ML."""
    backends: dict[str, Any] = {
        "torch": {"installed": False, "version": None, "mps_built": False, "mps_available": False},
        "mlx": {"installed": False, "version": None, "metal_available": False, "error": None},
        "coremltools": {"installed": False, "version": None},
    }

    try:
        import torch  # type: ignore[import-not-found]

        backends["torch"] = {
            "installed": True,
            "version": getattr(torch, "__version__", "unknown"),
            "mps_built": bool(torch.backends.mps.is_built()),
            "mps_available": bool(torch.backends.mps.is_available()),
        }
    except Exception:
        pass

    try:
        import coremltools as ct  # type: ignore[import-not-found]

        backends["coremltools"] = {
            "installed": True,
            "version": getattr(ct, "__version__", "unknown"),
        }
    except Exception:
        pass

    # MLX C++ Metal device initialization can SIGABRT inside macOS Seatbelt sandboxes
    # that deny IOAccelerator. Always probe MLX inside a short-lived child process first.
    mlx_probe_code = (
        "import json\n"
        "import mlx.core as mx\n"
        "ver = getattr(mx, '__version__', None)\n"
        "if ver is None:\n"
        "    import importlib.metadata as im\n"
        "    ver = im.version('mlx')\n"
        "avail = bool(mx.metal.is_available()) if hasattr(mx, 'metal') else True\n"
        "print(json.dumps({'version': ver, 'metal_available': avail}))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", mlx_probe_code],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            import json

            info = json.loads(proc.stdout.strip().splitlines()[-1])
            backends["mlx"] = {
                "installed": True,
                "version": info.get("version"),
                "metal_available": bool(info.get("metal_available", False)),
                "error": None,
            }
        else:
            stderr = (proc.stderr or "").strip()
            if "No module named 'mlx'" not in stderr:
                backends["mlx"]["error"] = (
                    f"exit={proc.returncode}: {stderr[:240]}" if stderr else f"exit={proc.returncode}"
                )
    except Exception as exc:
        backends["mlx"]["error"] = str(exc)

    return backends


def compute_slc_micro_batch(
    slc_mib: float,
    working_set_mib_per_sample: float,
    target_slc_occupancy: float = 0.5,
    max_batch: int = 64,
) -> dict[str, Any]:
    """Compute optimal micro-batch size B that keeps active tensors inside on-die SLC."""
    if working_set_mib_per_sample <= 0:
        raise ValueError("working_set_mib_per_sample must be > 0")
    if slc_mib <= 0:
        raise ValueError("slc_mib must be > 0")

    budget_mib = slc_mib * target_slc_occupancy
    raw_b = math.floor(budget_mib / working_set_mib_per_sample)
    recommended = max(1, min(int(raw_b), int(max_batch)))
    spills_at_b1 = working_set_mib_per_sample > slc_mib
    return {
        "recommended_batch_size": recommended,
        "slc_budget_mib": round(budget_mib, 3),
        "working_set_at_recommended_mib": round(recommended * working_set_mib_per_sample, 3),
        "single_sample_exceeds_slc": spills_at_b1,
    }


def probe_silicon_roofline(
    working_set_mib_per_sample: float | None = None,
    micro_batch_size: int | None = None,
) -> dict[str, Any]:
    """Probe Apple Silicon hardware Roofline specs, SLC budget, thermal state, and co-execution gate."""
    is_darwin = sys.platform == "darwin"
    arch = platform.machine()
    brand = _sysctl_str("machdep.cpu.brand_string") if is_darwin else platform.processor()
    hw_model = _sysctl_str("hw.model") if is_darwin else "unknown"
    mem_bytes = _sysctl_int("hw.memsize", 0) if is_darwin else 0
    p_cores = _sysctl_int("hw.perflevel0.physicalcpu", 0) if is_darwin else 0
    e_cores = _sysctl_int("hw.perflevel1.physicalcpu", 0) if is_darwin else 0
    total_cpus = _sysctl_int("hw.ncpu", 0) if is_darwin else (p_cores + e_cores)
    cacheline_bytes = _sysctl_int("hw.cachelinesize", 128) if is_darwin else 64
    p_cluster_l2_bytes = _sysctl_int("hw.l2cachesize", 0) if is_darwin else 0

    gpu_info = _probe_gpu_cores_and_agx()
    gpu_cores = gpu_info["gpu_cores"] or 10
    spec = lookup_chip_roofline_spec(brand or "Apple M4", gpu_cores=gpu_cores)
    thermal = query_macos_thermal_state()
    backends = _probe_backends_safely()

    gpu_fp32_tflops = round(gpu_cores * spec.fp32_tflops_per_gpu_core, 2)
    gpu_fp16_tflops = round(gpu_cores * spec.fp16_tflops_per_gpu_core, 2)
    ridge_point_fp16_flops_per_byte = round(
        (gpu_fp16_tflops * 1000.0) / spec.memory_bandwidth_gbps, 2
    )
    ridge_point_fp32_flops_per_byte = round(
        (gpu_fp32_tflops * 1000.0) / spec.memory_bandwidth_gbps, 2
    )

    is_fanless = (
        hw_model in _FANLESS_MAC_MODELS
        or "macbookair" in hw_model.lower()
    )

    # Detect sandboxed GPU isolation: Apple Silicon macOS machine where neither MPS nor MLX sees Metal
    torch_mps_ok = backends["torch"]["installed"] and backends["torch"]["mps_available"]
    mlx_metal_ok = backends["mlx"]["installed"] and backends["mlx"]["metal_available"]
    any_hw_backend_installed = backends["torch"]["installed"] or backends["mlx"]["installed"]
    sandbox_blocks_gpu = bool(
        is_darwin
        and arch == "arm64"
        and any_hw_backend_installed
        and not torch_mps_ok
        and not mlx_metal_ok
    )

    bw_tier = classify_memory_bandwidth_tier(spec.memory_bandwidth_gbps)
    if spec.has_gpu_neural_accelerators:
        routing_advice = (
            "M5 (Apple10) detected: prioritize MLX mx.compile and Metal 4 GPU Tensor ops on per-core "
            "Neural Accelerators before bridging across Core ML ANE."
        )
    elif bw_tier == "base_shared_bus":
        routing_advice = (
            f"M1-M4 base shared-bus tier ({spec.memory_bandwidth_gbps:.1f} GB/s, {spec.estimated_slc_mib:.0f} MiB SLC): "
            "use Pure-4D Core ML 16-Core ANE (`CPU_AND_NE`) alone when active working sets exceed 0.5x SLC "
            "to avoid ~30%-40% GPU+ANE DRAM contention; enable ETA-gated ANE+MLX co-execution only for SLC-resident shapes."
        )
    else:
        routing_advice = (
            f"M1-M4 wide-bus tier ({spec.memory_bandwidth_gbps:.1f} GB/s, {spec.estimated_slc_mib:.0f} MiB SLC): "
            "combine MLX mx.compile / fused Metal kernels with ETA-gated Core ML 16-Core ANE co-execution."
        )

    result: dict[str, Any] = {
        "platform": {
            "os": sys.platform,
            "arch": arch,
            "hw_model": hw_model,
            "chip_brand": brand or f"Apple {spec.family}",
            "cooling_profile": "passive_fanless" if is_fanless else "active_cooled",
        },
        "cpu": {
            "total_logical_cores": total_cpus,
            "performance_cores": p_cores,
            "efficiency_cores": e_cores,
            "cacheline_bytes": cacheline_bytes,
            "p_cluster_l2_mib": round(p_cluster_l2_bytes / (1024 * 1024), 2)
            if p_cluster_l2_bytes
            else None,
        },
        "accelerators": {
            "gpu_cores": gpu_cores,
            "agx_driver_class": gpu_info["agx_class"],
            "metal_family": spec.metal_family,
            "has_gpu_neural_accelerators": spec.has_gpu_neural_accelerators,
            "gpu_peak_fp32_tflops": gpu_fp32_tflops,
            "gpu_peak_fp16_tflops": gpu_fp16_tflops,
            "ane_cores": spec.ane_cores,
            "ane_peak_fp16_tflops": spec.ane_fp16_tflops,
            "combined_fp16_tflops": round(gpu_fp16_tflops + spec.ane_fp16_tflops, 2),
        },
        "unified_memory_roofline": {
            "total_memory_gib": round(mem_bytes / (1024**3), 2) if mem_bytes else None,
            "peak_bandwidth_gbps": spec.memory_bandwidth_gbps,
            "bandwidth_tier": bw_tier,
            "dual_engine_bandwidth_floor_gbps": DUAL_ENGINE_BANDWIDTH_FLOOR_GBPS,
            "estimated_slc_mib": spec.estimated_slc_mib,
            "slc_half_budget_mib": round(0.5 * spec.estimated_slc_mib, 3),
            "ridge_point_fp32_flops_per_byte": ridge_point_fp32_flops_per_byte,
            "ridge_point_fp16_flops_per_byte": ridge_point_fp16_flops_per_byte,
        },
        "thermal": thermal,
        "backends": backends,
        "sandbox_diagnostics": {
            "ioaccelerator_blocked_or_unavailable": sandbox_blocks_gpu,
            "note": (
                "Seatbelt sandbox appears to block Metal IOAccelerator in this process. "
                "Run apple-silicon-accel-mcp in macOS user space to access GPU & ANE."
                if sandbox_blocks_gpu
                else "Hardware probe completed cleanly."
            ),
        },
        "chip_spec": asdict(spec),
        "routing_recommendation": routing_advice,
    }

    if working_set_mib_per_sample is not None:
        slc_rec = compute_slc_micro_batch(
            slc_mib=spec.estimated_slc_mib,
            working_set_mib_per_sample=working_set_mib_per_sample,
        )
        result["slc_batch_recommendation"] = slc_rec
        eff_batch = micro_batch_size if (micro_batch_size is not None and micro_batch_size >= 1) else slc_rec["recommended_batch_size"]
        result["coexecution_gate"] = evaluate_coexecution_bandwidth_gate(
            spec=spec,
            working_set_mib=eff_batch * working_set_mib_per_sample,
        )

    return result
