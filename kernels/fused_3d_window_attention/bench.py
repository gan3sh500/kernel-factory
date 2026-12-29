"""Cold-HBM 3-mode latency benchmark for fused_3d_window_attention."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_3d_window_attention import (
    fused_3d_window_attention_compile,
    fused_3d_window_attention_inference,
    fused_3d_window_attention_training,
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
    compiled_fn = torch.compile(fused_3d_window_attention_compile, fullgraph=True)

    configs = [
        ("wan21_dit_16x32x32_w4x4x4", 1, 16, 16, 32, 32, 64, 4, 4, 4),
        ("ltx25_dit_16x32x32_w2x4x4_D128", 1, 12, 16, 32, 32, 128, 2, 4, 4),
    ]
    benchmarks = []
    for label, B, H, T, Hp, Wp, D, wt, wh, ww in configs:
        dtype = torch.bfloat16
        q = torch.randn((B, H, T, Hp, Wp, D), device=device, dtype=dtype) * 0.2
        k = torch.randn((B, H, T, Hp, Wp, D), device=device, dtype=dtype) * 0.2
        v = torch.randn((B, H, T, Hp, Wp, D), device=device, dtype=dtype) * 0.2
        do = torch.randn_like(q) * 0.2

        ref_ms = time_cold_hbm(lambda: reference_forward(q, k, v, wt, wh, ww))
        kern_ms = time_cold_hbm(lambda: fused_3d_window_attention_inference(q, k, v, wt, wh, ww))
        comp_ms = time_cold_hbm(lambda: compiled_fn(q, k, v, wt, wh, ww))

        def run_ref_bwd():
            qt, kt, vt = q.detach().requires_grad_(True), k.detach().requires_grad_(True), v.detach().requires_grad_(True)
            reference_forward(qt, kt, vt, wt, wh, ww).backward(do)

        def run_kern_bwd():
            qt, kt, vt = q.detach().requires_grad_(True), k.detach().requires_grad_(True), v.detach().requires_grad_(True)
            fused_3d_window_attention_training(qt, kt, vt, wt, wh, ww).backward(do)

        ref_tr_ms = time_cold_hbm(run_ref_bwd, warmup=3, iters=10)
        kern_tr_ms = time_cold_hbm(run_kern_bwd, warmup=3, iters=10)

        benchmarks.append(
            {
                "label": label,
                "dtype": "bfloat16",
                "shape": [B, H, T, Hp, Wp, D],
                "window": [wt, wh, ww],
                "inference": {
                    "reference_ms": round(ref_ms, 4),
                    "kernel_ms": round(kern_ms, 4),
                    "speedup": round(ref_ms / kern_ms, 3),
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
                "op": "fused_3d_window_attention",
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
