"""Standalone 3-mode cold-HBM roofline & telemetry benchmark for fused_qk_norm_rope."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_qk_norm_rope import (
    fused_qk_norm_rope_compile,
    fused_qk_norm_rope_inference,
    fused_qk_norm_rope_training,
)
from reference import reference_forward

GPU_SPECS = [
    ("T4", {"peak_gbps": 320.0}),
    ("L4", {"peak_gbps": 300.0}),
    ("A100-SXM4-80GB", {"peak_gbps": 2039.0}),
    ("A100", {"peak_gbps": 1555.0}),
    ("H100", {"peak_gbps": 3350.0}),
]


def _lookup_gpu_specs(gpu_name: str | None) -> dict | None:
    if not gpu_name:
        return None
    for k, v in GPU_SPECS:
        if k.upper() in gpu_name.upper():
            return v
    return None


def _query_gpu_telemetry() -> dict | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        name, sm, mem, pwr, lim, temp = [x.strip() for x in out.splitlines()[0].split(",")]
        return {"gpu_name": name, "sm_clock_mhz": float(sm), "mem_clock_mhz": float(mem), "power_draw_w": float(pwr), "power_limit_w": float(lim), "temp_c": float(temp)}
    except Exception:
        return None


def _time_fn(fn, warmup: int = 20, iters: int = 50, is_cuda: bool = False) -> float:
    for _ in range(warmup):
        fn()
    if is_cuda:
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
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _bench_case(label: str, B: int, L: int, H_q: int, H_k: int, D: int, dtype: torch.dtype, device: str, gpu_specs: dict | None) -> dict:
    is_cuda = device == "cuda"
    q = torch.randn((B, L, H_q, D), device=device, dtype=dtype)
    k = torch.randn((B, L, H_k, D), device=device, dtype=dtype)
    qw = torch.randn((D,), device=device, dtype=dtype)
    kw = torch.randn((D,), device=device, dtype=dtype)
    angles = torch.randn((L, D // 2), device=device, dtype=torch.float32)
    cos, sin = angles.cos(), angles.sin()

    bytes_moved = 2 * (q.numel() + k.numel()) * q.element_size()

    ref_ms = _time_fn(lambda: reference_forward(q, k, qw, kw, cos, sin), is_cuda=is_cuda)
    inf_ms = _time_fn(lambda: fused_qk_norm_rope_inference(q, k, qw, kw, cos, sin), is_cuda=is_cuda)

    comp_ms = None
    bf16_ok = (dtype != torch.bfloat16) or (is_cuda and torch.cuda.get_device_capability()[0] >= 8)
    if is_cuda and hasattr(torch, "compile") and bf16_ok:
        try:
            ck = torch.compile(fused_qk_norm_rope_compile, fullgraph=True)
            comp_ms = _time_fn(lambda: ck(q, k, qw, kw, cos, sin), warmup=15, iters=50, is_cuda=True)
        except Exception:
            comp_ms = None

    q_t, k_t = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
    qw_t, kw_t = qw.clone().requires_grad_(True), kw.clone().requires_grad_(True)
    dqo, dko = torch.randn_like(q), torch.randn_like(k)

    def _ref_tr():
        q_t.grad = k_t.grad = qw_t.grad = kw_t.grad = None
        rq, rk = reference_forward(q_t, k_t, qw_t, kw_t, cos, sin)
        ((rq * dqo).sum() + (rk * dko).sum()).backward()

    def _k_tr():
        q_t.grad = k_t.grad = qw_t.grad = kw_t.grad = None
        tq, tk = fused_qk_norm_rope_training(q_t, k_t, qw_t, kw_t, cos, sin)
        ((tq * dqo).sum() + (tk * dko).sum()).backward()

    ref_tr_ms = _time_fn(_ref_tr, warmup=10, iters=30, is_cuda=is_cuda)
    k_tr_ms = _time_fn(_k_tr, warmup=10, iters=30, is_cuda=is_cuda)

    gbps = (bytes_moved / 1e9) / (inf_ms / 1e3) if inf_ms > 0 else 0.0
    pct_bw = (gbps / gpu_specs["peak_gbps"] * 100.0) if gpu_specs else None

    return {
        "label": label,
        "dtype": str(dtype).replace("torch.", ""),
        "shape_q": [B, L, H_q, D],
        "shape_k": [B, L, H_k, D],
        "inference": {
            "reference_ms": round(ref_ms, 4),
            "kernel_ms": round(inf_ms, 4),
            "speedup": round(ref_ms / inf_ms, 3) if inf_ms > 0 else 0.0,
            "achieved_gbps": round(gbps, 2),
            "pct_peak_bandwidth": round(pct_bw, 1) if pct_bw is not None else None,
        },
        "compile": {
            "kernel_ms": round(comp_ms, 4) if comp_ms is not None else None,
            "speedup_vs_eager": round(ref_ms / comp_ms, 3) if (comp_ms and comp_ms > 0) else None,
        },
        "training_fwd_bwd": {
            "reference_ms": round(ref_tr_ms, 4),
            "kernel_ms": round(k_tr_ms, 4),
            "speedup": round(ref_tr_ms / k_tr_ms, 3) if k_tr_ms > 0 else 0.0,
        },
    }


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_cuda = device == "cuda"
    t0 = _query_gpu_telemetry() if is_cuda else None
    specs = _lookup_gpu_specs(t0["gpu_name"] if t0 else None)
    dt = torch.bfloat16 if is_cuda else torch.float32
    cases = [
        ("prefill_qwen3_gqa", 4, 512, 32, 8, 128, dt),
        ("decode_batch1_qwen3", 1, 1, 32, 8, 128, dt),
    ]
    results = [_bench_case(*c, device=device, gpu_specs=specs) for c in cases]
    t1 = _query_gpu_telemetry() if is_cuda else None
    print(json.dumps({"op": "fused_qk_norm_rope", "device": device, "gpu_specs": specs, "telemetry_before": t0, "telemetry_after": t1, "benchmarks": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
