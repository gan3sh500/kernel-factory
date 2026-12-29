"""Cold-HBM 3-mode latency & VRAM benchmark for fused_rl_logp_entropy_kl."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_rl_logp_entropy_kl import (
    fused_rl_logp_entropy_kl_compile,
    fused_rl_logp_entropy_kl_inference,
    fused_rl_logp_entropy_kl_training,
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
    gpu_name = tel_before.get("gpu_name", "unknown")
    peak_gbps = next((v for k, v in GPU_PEAK_GBPS.items() if k in gpu_name), 300.0)
    compiled_fn = torch.compile(fused_rl_logp_entropy_kl_compile, fullgraph=True)

    configs = [
        ("qwen3_rl_N512_V152064", 512, 152064),
        ("llama3_rl_N1024_V128256", 1024, 128256),
    ]
    benchmarks = []
    for label, N, V in configs:
        dtype = torch.bfloat16
        logits = torch.randn((N, V), device=device, dtype=dtype)
        targets = torch.randint(0, V, (N,), device=device, dtype=torch.int64)
        ref_logp = torch.full((N,), -10.0, device=device, dtype=torch.float32)

        ref_ms = time_cold_hbm(lambda: reference_forward(logits, targets, ref_logp))
        kern_ms = time_cold_hbm(lambda: fused_rl_logp_entropy_kl_inference(logits, targets, ref_logp))
        comp_ms = time_cold_hbm(lambda: compiled_fn(logits, targets, ref_logp))

        def run_ref_bwd():
            lt = logits.detach().requires_grad_(True)
            lp, ent, kl = reference_forward(lt, targets, ref_logp)
            (lp.sum() + 0.01 * ent.sum() - 0.1 * kl.sum()).backward()

        def run_kern_bwd():
            lt = logits.detach().requires_grad_(True)
            lp, ent, kl = fused_rl_logp_entropy_kl_training(lt, targets, ref_logp)
            (lp.sum() + 0.01 * ent.sum() - 0.1 * kl.sum()).backward()

        ref_tr_ms = time_cold_hbm(run_ref_bwd, warmup=3, iters=10)
        kern_tr_ms = time_cold_hbm(run_kern_bwd, warmup=3, iters=10)

        # Read logits (N*V*2B)
        total_bytes = N * V * 2
        gbps = (total_bytes / (kern_ms * 1e-3)) / 1e9
        benchmarks.append(
            {
                "label": label,
                "dtype": "bfloat16",
                "shape": [N, V],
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
                "op": "fused_rl_logp_entropy_kl",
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
