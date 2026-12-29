"""Standalone 3-mode cold-HBM roofline & telemetry benchmark for gated_delta_net."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
import torch.nn.functional as F
from gated_delta_net import (
    gated_delta_net_compile,
    gated_delta_net_inference,
    gated_delta_net_training,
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


def _time_fn(fn, warmup: int = 5, iters: int = 20, is_cuda: bool = False) -> float:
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


def _bench_case(label: str, B: int, H: int, L: int, D: int, dtype: torch.dtype, device: str) -> dict:
    is_cuda = device == "cuda"
    q = F.normalize(torch.randn((B, H, L, D), device=device, dtype=dtype), dim=-1)
    k = F.normalize(torch.randn((B, H, L, D), device=device, dtype=dtype), dim=-1)
    v = torch.randn((B, H, L, D), device=device, dtype=dtype) * 0.5
    g = -F.softplus(torch.randn((B, H, L), device=device, dtype=dtype)) * 0.2
    beta = torch.sigmoid(torch.randn((B, H, L), device=device, dtype=dtype))

    ref_ms = _time_fn(lambda: reference_forward(q, k, v, g, beta), warmup=3, iters=10, is_cuda=is_cuda)
    inf_ms = _time_fn(lambda: gated_delta_net_inference(q, k, v, g, beta), warmup=10, iters=30, is_cuda=is_cuda)

    comp_ms = None
    bf16_ok = (dtype != torch.bfloat16) or (is_cuda and torch.cuda.get_device_capability()[0] >= 8)
    if is_cuda and hasattr(torch, "compile") and bf16_ok:
        try:
            ck = torch.compile(gated_delta_net_compile, fullgraph=True)
            comp_ms = _time_fn(lambda: ck(q, k, v, g, beta), warmup=10, iters=30, is_cuda=True)
        except Exception:
            comp_ms = None

    q_t, k_t, v_t = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    g_t, b_t = g.clone().requires_grad_(True), beta.clone().requires_grad_(True)
    do = torch.randn_like(q)

    def _ref_tr():
        q_t.grad = k_t.grad = v_t.grad = g_t.grad = b_t.grad = None
        (reference_forward(q_t, k_t, v_t, g_t, b_t) * do).sum().backward()

    def _k_tr():
        q_t.grad = k_t.grad = v_t.grad = g_t.grad = b_t.grad = None
        (gated_delta_net_training(q_t, k_t, v_t, g_t, b_t) * do).sum().backward()

    ref_tr_ms = _time_fn(_ref_tr, warmup=2, iters=5, is_cuda=is_cuda)
    k_tr_ms = _time_fn(_k_tr, warmup=5, iters=15, is_cuda=is_cuda)

    return {
        "label": label,
        "dtype": str(dtype).replace("torch.", ""),
        "shape": [B, H, L, D],
        "inference": {
            "reference_ms": round(ref_ms, 4),
            "kernel_ms": round(inf_ms, 4),
            "speedup": round(ref_ms / inf_ms, 3) if inf_ms > 0 else 0.0,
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
        ("prefill_256", 4, 8, 256, 64, dt),
        ("prefill_512", 4, 8, 512, 64, dt),
    ]
    results = [_bench_case(*c, device=device) for c in cases]
    t1 = _query_gpu_telemetry() if is_cuda else None
    print(json.dumps({"op": "gated_delta_net", "device": device, "gpu_specs": specs, "telemetry_before": t0, "telemetry_after": t1, "benchmarks": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
