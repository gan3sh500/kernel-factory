"""Cold-HBM latency benchmark for fused_muon_newton_schulz."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_muon_newton_schulz import (
    fused_muon_newton_schulz_compile,
    fused_muon_newton_schulz_inference,
)
from reference import reference_forward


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


def time_cold_hbm(fn, warmup: int = 5, iters: int = 20) -> float:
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
    compiled_fn = torch.compile(fused_muon_newton_schulz_compile, fullgraph=True)

    configs = [
        ("muon_2048x4096_5steps", 2048, 4096, 5),
        ("muon_4096x4096_5steps", 4096, 4096, 5),
    ]
    benchmarks = []
    for label, M, N, steps in configs:
        G = torch.randn((M, N), device=device, dtype=torch.bfloat16)
        ref_ms = time_cold_hbm(lambda: reference_forward(G, steps))
        kern_ms = time_cold_hbm(lambda: fused_muon_newton_schulz_inference(G, steps))
        comp_ms = time_cold_hbm(lambda: compiled_fn(G, steps))
        benchmarks.append(
            {
                "label": label,
                "dtype": "bfloat16",
                "shape": [M, N],
                "steps": steps,
                "inference": {
                    "reference_ms": round(ref_ms, 4),
                    "kernel_ms": round(kern_ms, 4),
                    "speedup": round(ref_ms / kern_ms, 3),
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
                "op": "fused_muon_newton_schulz",
                "device": device,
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
