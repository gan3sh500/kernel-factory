"""Cold-HBM latency & roofline benchmark for fused_fp8_kv_cache_write."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_fp8_kv_cache_write import (
    fused_fp8_kv_cache_write_compile,
    fused_fp8_kv_cache_write_inference,
)
from reference import reference_forward

GPU_PEAK_GBPS = {"NVIDIA L4": 300.0, "Tesla T4": 320.0, "NVIDIA A100": 2039.0, "NVIDIA H100": 3350.0}


def get_gpu_telemetry() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_name": parts[0],
            "sm_clock_mhz": float(parts[1]),
            "mem_clock_mhz": float(parts[2]),
            "power_draw_w": float(parts[3]),
            "power_limit_w": float(parts[4]),
            "temp_c": float(parts[5]),
        }
    except Exception:
        return {}


def time_cold_hbm(fn, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    l2_flush = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        l2_flush.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return times[len(times) // 2]


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tel_before = get_gpu_telemetry()
    gpu_name = tel_before.get("gpu_name", "unknown")
    peak_gbps = next((v for k, v in GPU_PEAK_GBPS.items() if k in gpu_name), 300.0)
    compiled_fn = torch.compile(fused_fp8_kv_cache_write_compile, fullgraph=True)

    configs = [
        ("prefill_B4_H8_L2048_D128", 4, 8, 2048, 4096, 128),
        ("decode_B32_H8_L1_D128", 32, 8, 1, 4096, 128),
    ]
    benchmarks = []
    for label, B, H, L_new, MAX_L, D in configs:
        k = torch.randn((B, H, L_new, D), device=device, dtype=torch.bfloat16)
        v = torch.randn((B, H, L_new, D), device=device, dtype=torch.bfloat16)
        kc = torch.zeros((B, H, MAX_L, D), device=device, dtype=torch.float8_e4m3fn)
        vc = torch.zeros((B, H, MAX_L, D), device=device, dtype=torch.float8_e4m3fn)
        ks = torch.zeros((B, H, MAX_L), device=device, dtype=torch.float32)
        vs = torch.zeros((B, H, MAX_L), device=device, dtype=torch.float32)
        slots = torch.arange(0, L_new, device=device, dtype=torch.int64)

        ref_ms = time_cold_hbm(lambda: reference_forward(k, v, kc, vc, ks, vs, slots))
        kern_ms = time_cold_hbm(lambda: fused_fp8_kv_cache_write_inference(k, v, kc, vc, ks, vs, slots))
        comp_ms = time_cold_hbm(lambda: compiled_fn(k, v, kc, vc, ks, vs, slots))

        # Read k, v (2*2B) + write kc, vc (2*1B) + scales (2*4B/D)
        total_bytes = B * H * L_new * (D * 6 + 8)
        gbps = (total_bytes / (kern_ms * 1e-3)) / 1e9
        benchmarks.append(
            {
                "label": label,
                "dtype": "bfloat16",
                "shape": [B, H, L_new, MAX_L, D],
                "inference": {
                    "reference_ms": round(ref_ms, 4),
                    "kernel_ms": round(kern_ms, 4),
                    "speedup": round(ref_ms / kern_ms, 3),
                    "achieved_gbps": round(gbps, 2),
                    "pct_peak_bandwidth": round(100.0 * gbps / peak_gbps, 1),
                },
                "compile": {
                    "kernel_ms": round(comp_ms, 4),
                    "speedup_vs_eager": round(ref_ms / comp_ms, 3),
                },
            }
        )

    tel_after = get_gpu_telemetry()
    print(
        json.dumps(
            {
                "op": "fused_fp8_kv_cache_write",
                "device": device,
                "gpu_specs": {"peak_gbps": peak_gbps},
                "telemetry_before": tel_before,
                "telemetry_after": tel_after,
                "benchmarks": benchmarks,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
