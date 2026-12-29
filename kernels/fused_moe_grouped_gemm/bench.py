"""Cold-HBM 3-mode latency benchmark for fused_moe_grouped_gemm."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_moe_grouped_gemm import (
    fused_moe_grouped_gemm_compile,
    fused_moe_grouped_gemm_inference,
    fused_moe_grouped_gemm_training,
)
from reference import make_grouped_inputs, reference_forward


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
    compiled_fn = torch.compile(fused_moe_grouped_gemm_compile, fullgraph=True)

    configs = [
        ("qwen3_moe_128e_M8192", 8192, 128, 1024, 512),
        ("deepseek_ergo_256e_M8192", 8192, 256, 1024, 512),
    ]
    benchmarks = []
    for label, M, E, K, N in configs:
        dtype = torch.bfloat16
        x, w, offsets = make_grouped_inputs(M, E, K, N, device, dtype)
        max_m = int((offsets[1:] - offsets[:-1]).max().item())
        dy = torch.randn((M, N), device=device, dtype=dtype) * 0.1

        ref_ms = time_cold_hbm(lambda: reference_forward(x, w, offsets))
        kern_ms = time_cold_hbm(lambda: fused_moe_grouped_gemm_inference(x, w, offsets, max_m))
        comp_ms = time_cold_hbm(lambda: compiled_fn(x, w, offsets, max_m))

        def run_ref_bwd():
            xt = x.detach().requires_grad_(True)
            wt = w.detach().requires_grad_(True)
            reference_forward(xt, wt, offsets).backward(dy)

        def run_kern_bwd():
            xt = x.detach().requires_grad_(True)
            wt = w.detach().requires_grad_(True)
            fused_moe_grouped_gemm_training(xt, wt, offsets, max_m).backward(dy)

        ref_tr_ms = time_cold_hbm(run_ref_bwd, warmup=3, iters=10)
        kern_tr_ms = time_cold_hbm(run_kern_bwd, warmup=3, iters=10)

        tflops = (2.0 * M * K * N) / (kern_ms * 1e-3) / 1e12
        benchmarks.append(
            {
                "label": label,
                "dtype": "bfloat16",
                "shape": [M, E, K, N],
                "inference": {
                    "reference_ms": round(ref_ms, 4),
                    "kernel_ms": round(kern_ms, 4),
                    "speedup": round(ref_ms / kern_ms, 3),
                    "achieved_tflops": round(tflops, 2),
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
                "op": "fused_moe_grouped_gemm",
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
