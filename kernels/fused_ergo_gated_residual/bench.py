"""Cold-HBM 3-mode latency & roofline benchmark for fused_ergo_gated_residual."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_ergo_gated_residual import (
    fused_ergo_gated_residual_compile,
    fused_ergo_gated_residual_inference,
    fused_ergo_gated_residual_training,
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
    compiled_fn = torch.compile(fused_ergo_gated_residual_compile, fullgraph=True)

    configs = [
        ("ergo_1.1t_4096x4096", 4096, 4096),
        ("ergo_1.1t_decode_1x4096", 1, 4096),
    ]
    benchmarks = []
    for label, rows, D in configs:
        dtype = torch.bfloat16
        x = torch.randn((rows, D), device=device, dtype=dtype)
        res = torch.randn((rows, D), device=device, dtype=torch.float32)
        w = torch.randn((D,), device=device, dtype=dtype) * 0.5 + 1.0
        g = torch.randn((D,), device=device, dtype=dtype) * 0.5
        dy = torch.randn((rows, D), device=device, dtype=torch.float32) * 0.2

        ref_ms = time_cold_hbm(lambda: reference_forward(x, res, w, g))
        kern_ms = time_cold_hbm(lambda: fused_ergo_gated_residual_inference(x, res, w, g))
        comp_ms = time_cold_hbm(lambda: compiled_fn(x, res, w, g))

        def run_ref_bwd():
            xt, rt, wt, gt = (
                x.detach().requires_grad_(True),
                res.detach().requires_grad_(True),
                w.detach().requires_grad_(True),
                g.detach().requires_grad_(True),
            )
            reference_forward(xt, rt, wt, gt).backward(dy)

        def run_kern_bwd():
            xt, rt, wt, gt = (
                x.detach().requires_grad_(True),
                res.detach().requires_grad_(True),
                w.detach().requires_grad_(True),
                g.detach().requires_grad_(True),
            )
            fused_ergo_gated_residual_training(xt, rt, wt, gt).backward(dy)

        ref_tr_ms = time_cold_hbm(run_ref_bwd, warmup=5, iters=20)
        kern_tr_ms = time_cold_hbm(run_kern_bwd, warmup=5, iters=20)

        # Read x (bf16: 2B) + read res (fp32: 4B) + write y (fp32: 4B) = 10B/elem
        total_bytes = rows * D * 10
        gbps = (total_bytes / (kern_ms * 1e-3)) / 1e9
        benchmarks.append(
            {
                "label": label,
                "dtype": "bfloat16",
                "shape": [rows, D],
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
                "op": "fused_ergo_gated_residual",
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
