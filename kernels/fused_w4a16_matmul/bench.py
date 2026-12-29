"""Cold-HBM 3-mode latency & roofline benchmark for fused_w4a16_matmul."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_w4a16_matmul import (
    fused_w4a16_matmul_compile,
    fused_w4a16_matmul_inference,
    fused_w4a16_matmul_training,
)
from reference import pack_w4_symmetric, reference_forward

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


def time_cold_hbm(fn, warmup: int = 10, iters: int = 30) -> float:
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
    compiled_fn = torch.compile(fused_w4a16_matmul_compile, fullgraph=True)

    configs = [
        ("decode_B1_4096x14336", 1, 4096, 14336, 128),
        ("decode_B16_4096x14336", 16, 4096, 14336, 128),
    ]
    benchmarks = []
    for label, M, K, N, G in configs:
        dtype = torch.bfloat16
        x = torch.randn((M, K), device=device, dtype=dtype) * 0.1
        w = torch.randn((N, K), device=device, dtype=dtype) * (K ** -0.5)
        qweight, scales = pack_w4_symmetric(w, G)
        dy = torch.randn((M, N), device=device, dtype=dtype) * 0.1

        ref_ms = time_cold_hbm(lambda: reference_forward(x, qweight, scales, G))
        kern_ms = time_cold_hbm(lambda: fused_w4a16_matmul_inference(x, qweight, scales, G))
        comp_ms = time_cold_hbm(lambda: compiled_fn(x, qweight, scales, G))

        def run_ref_bwd():
            xt = x.detach().requires_grad_(True)
            reference_forward(xt, qweight, scales, G).backward(dy)

        def run_kern_bwd():
            xt = x.detach().requires_grad_(True)
            fused_w4a16_matmul_training(xt, qweight, scales, G).backward(dy)

        ref_tr_ms = time_cold_hbm(run_ref_bwd, warmup=5, iters=15)
        kern_tr_ms = time_cold_hbm(run_kern_bwd, warmup=5, iters=15)

        # Bytes: qweight (N*K//2) + scales (N*K//G*2) + x (M*K*2) + out (M*N*2)
        total_bytes = (N * K // 2) + (N * (K // G) * 2) + (M * K * 2) + (M * N * 2)
        gbps = (total_bytes / (kern_ms * 1e-3)) / 1e9
        benchmarks.append(
            {
                "label": label,
                "dtype": "bfloat16",
                "shape": [M, K, N, G],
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
                "training_fwd_bwd": {
                    "reference_ms": round(ref_tr_ms, 4),
                    "kernel_ms": round(kern_tr_ms, 4),
                    "speedup": round(ref_tr_ms / kern_tr_ms, 3),
                },
            }
        )

    tel_after = get_gpu_telemetry()
    print(
        json.dumps(
            {
                "op": "fused_w4a16_matmul",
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
