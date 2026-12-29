"""Standalone 3-mode cold-HBM roofline & telemetry benchmark for fused_mla_qk_rope."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_mla_qk_rope import (
    fused_mla_qk_rope_compile,
    fused_mla_qk_rope_inference,
    fused_mla_qk_rope_training,
)
from reference import reference_forward

GPU_SPECS = [("T4", {"peak_gbps": 320.0}), ("L4", {"peak_gbps": 300.0}), ("A100", {"peak_gbps": 1555.0}), ("H100", {"peak_gbps": 3350.0})]


def _lookup_gpu_specs(name: str | None):
    if not name:
        return None
    for k, v in GPU_SPECS:
        if k.upper() in name.upper():
            return v
    return None


def _query_gpu_telemetry():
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


def _time_fn(fn, warmup: int = 15, iters: int = 40, is_cuda: bool = False) -> float:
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


def _bench_case(label: str, B: int, L: int, H: int, Dn: int, Dp: int, dtype: torch.dtype, device: str, gpu_specs: dict | None) -> dict:
    is_cuda = device == "cuda"
    qn = torch.randn((B, L, H, Dn), device=device, dtype=dtype)
    qp = torch.randn((B, L, H, Dp), device=device, dtype=dtype)
    kn = torch.randn((B, L, H, Dn), device=device, dtype=dtype)
    kp = torch.randn((B, L, 1, Dp), device=device, dtype=dtype)
    angles = torch.randn((L, Dp // 2), device=device, dtype=torch.float32)
    cos, sin = angles.cos(), angles.sin()

    bytes_moved = (qn.numel() + qp.numel() + kn.numel() + kp.numel() + 2 * B * L * H * (Dn + Dp)) * qn.element_size()
    ref_ms = _time_fn(lambda: reference_forward(qn, qp, kn, kp, cos, sin), is_cuda=is_cuda)
    inf_ms = _time_fn(lambda: fused_mla_qk_rope_inference(qn, qp, kn, kp, cos, sin), is_cuda=is_cuda)

    comp_ms = None
    bf16_ok = (dtype != torch.bfloat16) or (is_cuda and torch.cuda.get_device_capability()[0] >= 8)
    if is_cuda and hasattr(torch, "compile") and bf16_ok:
        try:
            ck = torch.compile(fused_mla_qk_rope_compile, fullgraph=True)
            comp_ms = _time_fn(lambda: ck(qn, qp, kn, kp, cos, sin), is_cuda=True)
        except Exception:
            comp_ms = None

    qn_t, qp_t, kn_t, kp_t = [t.clone().requires_grad_(True) for t in (qn, qp, kn, kp)]
    dqo = torch.randn((B, L, H, Dn + Dp), device=device, dtype=dtype)
    dko = torch.randn((B, L, H, Dn + Dp), device=device, dtype=dtype)

    def _ref_tr():
        qn_t.grad = qp_t.grad = kn_t.grad = kp_t.grad = None
        rq, rk = reference_forward(qn_t, qp_t, kn_t, kp_t, cos, sin)
        ((rq * dqo).sum() + (rk * dko).sum()).backward()

    def _k_tr():
        qn_t.grad = qp_t.grad = kn_t.grad = kp_t.grad = None
        tq, tk = fused_mla_qk_rope_training(qn_t, qp_t, kn_t, kp_t, cos, sin)
        ((tq * dqo).sum() + (tk * dko).sum()).backward()

    ref_tr_ms = _time_fn(_ref_tr, warmup=10, iters=25, is_cuda=is_cuda)
    k_tr_ms = _time_fn(_k_tr, warmup=10, iters=25, is_cuda=is_cuda)

    gbps = (bytes_moved / 1e9) / (inf_ms / 1e3) if inf_ms > 0 else 0.0
    pct_bw = (gbps / gpu_specs["peak_gbps"] * 100.0) if gpu_specs else None

    return {
        "label": label,
        "dtype": str(dtype).replace("torch.", ""),
        "shape": [B, L, H, Dn, Dp],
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
        ("deepseek_v32_L2048_H32", 1, 2048, 32, 128, 64, dt),
        ("deepseek_v32_decode_B1", 1, 1, 32, 128, 64, dt),
    ]
    results = [_bench_case(*c, device=device, gpu_specs=specs) for c in cases]
    t1 = _query_gpu_telemetry() if is_cuda else None
    print(json.dumps({"op": "fused_mla_qk_rope", "device": device, "gpu_specs": specs, "telemetry_before": t0, "telemetry_after": t1, "benchmarks": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
