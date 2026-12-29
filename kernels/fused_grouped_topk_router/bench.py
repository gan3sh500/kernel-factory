"""Standalone 3-mode latency, cold-HBM roofline, and GPU telemetry benchmark for fused_grouped_topk_router."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_grouped_topk_router import (
    fused_grouped_topk_router_compile,
    fused_grouped_topk_router_inference,
    fused_grouped_topk_router_training,
)
from reference import reference_forward

GPU_SPECS: list[tuple[str, dict[str, float]]] = [
    ("T4", {"peak_gbps": 320.0, "peak_tflops_fp16": 65.0, "peak_tflops_fp32": 8.1}),
    ("L4", {"peak_gbps": 300.0, "peak_tflops_fp16": 121.0, "peak_tflops_fp32": 30.3}),
    ("A100-SXM4-80GB", {"peak_gbps": 2039.0, "peak_tflops_fp16": 312.0, "peak_tflops_fp32": 19.5}),
    ("A100", {"peak_gbps": 1555.0, "peak_tflops_fp16": 312.0, "peak_tflops_fp32": 19.5}),
    ("H100", {"peak_gbps": 3350.0, "peak_tflops_fp16": 989.0, "peak_tflops_fp32": 67.0}),
]


def _lookup_gpu_specs(gpu_name: str | None) -> dict[str, float] | None:
    if not gpu_name:
        return None
    upper = gpu_name.upper()
    for key, specs in GPU_SPECS:
        if key.upper() in upper:
            return specs
    return None


def _query_gpu_telemetry() -> dict | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        name, sm_clk, mem_clk, pwr, pwr_lim, temp = [x.strip() for x in out.splitlines()[0].split(",")]
        return {
            "gpu_name": name,
            "sm_clock_mhz": float(sm_clk),
            "mem_clock_mhz": float(mem_clk),
            "power_draw_w": float(pwr),
            "power_limit_w": float(pwr_lim),
            "temp_c": float(temp),
        }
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


def _bench_case(
    label: str,
    n_tokens: int,
    n_experts: int,
    n_group: int,
    topk_group: int,
    top_k: int,
    dtype: torch.dtype,
    device: str,
    gpu_specs: dict[str, float] | None,
) -> dict:
    is_cuda = device == "cuda"
    logits = torch.randn((n_tokens, n_experts), device=device, dtype=dtype)
    bias = torch.randn((n_experts,), device=device, dtype=torch.float32) * 0.1

    # Bytes moved: read logits + write indices (int64) + write weights (fp32)
    bytes_moved = n_tokens * n_experts * logits.element_size() + n_tokens * top_k * (8 + 4)

    ref_ms = _time_fn(
        lambda: reference_forward(logits, bias, top_k=top_k, n_group=n_group, topk_group=topk_group),
        is_cuda=is_cuda,
    )
    inf_ms = _time_fn(
        lambda: fused_grouped_topk_router_inference(
            logits, bias, top_k=top_k, n_group=n_group, topk_group=topk_group
        ),
        is_cuda=is_cuda,
    )

    comp_ms = None
    bf16_ok = (dtype != torch.bfloat16) or (is_cuda and torch.cuda.get_device_capability()[0] >= 8)
    if is_cuda and hasattr(torch, "compile") and bf16_ok:
        try:
            compiled_k = torch.compile(fused_grouped_topk_router_compile, fullgraph=True)
            comp_ms = _time_fn(
                lambda: compiled_k(logits, bias, top_k=top_k, n_group=n_group, topk_group=topk_group),
                warmup=15,
                iters=50,
                is_cuda=True,
            )
        except Exception:
            comp_ms = None

    l_tr = logits.clone().detach().requires_grad_(True)
    dw = torch.randn((n_tokens, top_k), device=device, dtype=torch.float32)

    def _ref_train():
        l_tr.grad = None
        _, w = reference_forward(l_tr, bias, top_k=top_k, n_group=n_group, topk_group=topk_group)
        w.backward(dw)

    def _k_train():
        l_tr.grad = None
        _, w = fused_grouped_topk_router_training(
            l_tr, bias, top_k=top_k, n_group=n_group, topk_group=topk_group
        )
        w.backward(dw)

    ref_tr_ms = _time_fn(_ref_train, warmup=10, iters=30, is_cuda=is_cuda)
    k_tr_ms = _time_fn(_k_train, warmup=10, iters=30, is_cuda=is_cuda)

    achieved_gbps = (bytes_moved / 1e9) / (inf_ms / 1e3) if inf_ms > 0 else 0.0
    pct_bw = (achieved_gbps / gpu_specs["peak_gbps"] * 100.0) if gpu_specs else None

    return {
        "label": label,
        "dtype": str(dtype).replace("torch.", ""),
        "n_tokens": n_tokens,
        "n_experts": n_experts,
        "top_k": top_k,
        "inference": {
            "reference_ms": round(ref_ms, 4),
            "kernel_ms": round(inf_ms, 4),
            "speedup": round(ref_ms / inf_ms, 3) if inf_ms > 0 else 0.0,
            "achieved_gbps": round(achieved_gbps, 2),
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
    telemetry_before = _query_gpu_telemetry() if is_cuda else None
    gpu_specs = _lookup_gpu_specs(telemetry_before["gpu_name"] if telemetry_before else None)

    cases = [
        ("prefill_nemotron_128e", 4096, 128, 8, 4, 6, torch.bfloat16 if is_cuda else torch.float32),
        ("prefill_deepseek_256e", 4096, 256, 8, 4, 8, torch.bfloat16 if is_cuda else torch.float32),
        ("decode_batch1_128e", 1, 128, 8, 4, 6, torch.bfloat16 if is_cuda else torch.float32),
    ]
    results = [_bench_case(*c, device=device, gpu_specs=gpu_specs) for c in cases]
    telemetry_after = _query_gpu_telemetry() if is_cuda else None

    payload = {
        "op": "fused_grouped_topk_router",
        "device": device,
        "gpu_specs": gpu_specs,
        "telemetry_before": telemetry_before,
        "telemetry_after": telemetry_after,
        "benchmarks": results,
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
