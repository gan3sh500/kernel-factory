"""Standalone 3-mode latency, GPU roofline (T4/L4/G4/A100), and telemetry benchmark."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from mamba_rms_norm_gated import (
    mamba_rms_norm_gated_compile,
    mamba_rms_norm_gated_inference,
    mamba_rms_norm_gated_training,
)
from reference import reference_forward

# Theoretical peak HBM bandwidth (GB/s) and FP16/BF16 Tensor Core TFLOP/s for common Colab GPUs.
GPU_SPECS: list[tuple[str, dict[str, float]]] = [
    ("T4", {"peak_gbps": 320.0, "peak_tflops_fp16": 65.0, "peak_tflops_fp32": 8.1}),
    ("L4", {"peak_gbps": 300.0, "peak_tflops_fp16": 121.0, "peak_tflops_fp32": 30.3}),
    ("A100-SXM4-80GB", {"peak_gbps": 2039.0, "peak_tflops_fp16": 312.0, "peak_tflops_fp32": 19.5}),
    ("A100-PCIE-80GB", {"peak_gbps": 1935.0, "peak_tflops_fp16": 312.0, "peak_tflops_fp32": 19.5}),
    ("A100", {"peak_gbps": 1555.0, "peak_tflops_fp16": 312.0, "peak_tflops_fp32": 19.5}),
    ("RTX PRO 6000", {"peak_gbps": 1792.0, "peak_tflops_fp16": 500.0, "peak_tflops_fp32": 125.0}),
    ("L40S", {"peak_gbps": 864.0, "peak_tflops_fp16": 362.0, "peak_tflops_fp32": 91.6}),
    ("G4", {"peak_gbps": 864.0, "peak_tflops_fp16": 362.0, "peak_tflops_fp32": 91.6}),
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
        line = out.splitlines()[0]
        name, sm_clk, mem_clk, pwr, pwr_lim, temp = [x.strip() for x in line.split(",")]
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
        # 256 MB L2 cache flush buffer (larger than L2 on T4/L4/A100/G4/H100)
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
        # Return median cold-HBM time to reduce outlier noise
        return times[len(times) // 2]
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _roofline_estimate(
    bytes_moved: int,
    est_flops: int,
    kernel_ms: float,
    gpu_specs: dict[str, float] | None,
) -> dict:
    achieved_gbps = (bytes_moved / 1e9) / (kernel_ms / 1e3) if kernel_ms > 0 else 0.0
    achieved_tflops = (est_flops / 1e12) / (kernel_ms / 1e3) if kernel_ms > 0 else 0.0
    arith_intensity = est_flops / bytes_moved if bytes_moved > 0 else 0.0

    out = {
        "achieved_gbps": round(achieved_gbps, 2),
        "achieved_tflops": round(achieved_tflops, 4),
        "arithmetic_intensity_flops_per_byte": round(arith_intensity, 3),
    }
    if gpu_specs:
        peak_gbps = gpu_specs["peak_gbps"]
        peak_tflops = gpu_specs["peak_tflops_fp32"]
        ridge_point = (peak_tflops * 1e3) / peak_gbps
        bottleneck = "memory-bound" if arith_intensity < ridge_point else "compute-bound"
        pct_bw = (achieved_gbps / peak_gbps) * 100.0
        pct_compute = (achieved_tflops / peak_tflops) * 100.0
        utilization = pct_bw if bottleneck == "memory-bound" else pct_compute
        out.update(
            {
                "peak_gbps": peak_gbps,
                "pct_peak_bandwidth": round(pct_bw, 1),
                "bottleneck": bottleneck,
                "near_gpu_limit": utilization >= 70.0,
                "roofline_verdict": (
                    f"{round(utilization, 1)}% of peak ({bottleneck}) - near hardware limit"
                    if utilization >= 70.0
                    else f"{round(utilization, 1)}% of peak ({bottleneck}) - headroom available"
                ),
            }
        )
    return out


def _bench_dtype(
    shape: tuple[int, ...],
    group_size: int,
    dtype: torch.dtype,
    device: str,
    gpu_specs: dict[str, float] | None,
) -> dict:
    is_cuda = device == "cuda"
    x = torch.randn(shape, device=device, dtype=dtype)
    weight = torch.randn(shape[-1], device=device, dtype=dtype)
    gate = torch.randn(shape, device=device, dtype=dtype)

    n_elems = x.numel()
    elem_bytes = x.element_size()
    # Forward: read x, read gate, write y (+ weight)
    fwd_bytes = (3 * n_elems + shape[-1]) * elem_bytes
    fwd_flops = 6 * n_elems  # ~3 MACs/elem

    ref_ms = _time_fn(
        lambda: reference_forward(x, weight, gate=gate, group_size=group_size),
        is_cuda=is_cuda,
    )
    inf_ms = _time_fn(
        lambda: mamba_rms_norm_gated_inference(x, weight, gate=gate, group_size=group_size),
        is_cuda=is_cuda,
    )

    # Compile mode
    comp_ms = None
    if is_cuda and hasattr(torch, "compile"):
        try:
            compiled_k = torch.compile(mamba_rms_norm_gated_compile, fullgraph=True)
            comp_ms = _time_fn(
                lambda: compiled_k(x, weight, gate=gate, group_size=group_size),
                warmup=15,
                iters=100,
                is_cuda=True,
            )
        except Exception:
            comp_ms = None

    # Training mode (forward + backward)
    x_tr = x.clone().detach().requires_grad_(True)
    w_tr = weight.clone().detach().requires_grad_(True)
    g_tr = gate.clone().detach().requires_grad_(True)
    dy = torch.randn_like(x)

    def _train_step():
        x_tr.grad = w_tr.grad = g_tr.grad = None
        y = mamba_rms_norm_gated_training(x_tr, w_tr, gate=g_tr, group_size=group_size)
        y.backward(dy)

    def _ref_train_step():
        x_tr.grad = w_tr.grad = g_tr.grad = None
        y = reference_forward(x_tr, w_tr, gate=g_tr, group_size=group_size)
        y.backward(dy)

    ref_train_ms = _time_fn(_ref_train_step, warmup=10, iters=50, is_cuda=is_cuda)
    train_ms = _time_fn(_train_step, warmup=10, iters=50, is_cuda=is_cuda)

    return {
        "dtype": str(dtype).replace("torch.", ""),
        "shape": list(shape),
        "group_size": group_size,
        "inference": {
            "reference_ms": round(ref_ms, 4),
            "kernel_ms": round(inf_ms, 4),
            "speedup": round(ref_ms / inf_ms, 3) if inf_ms > 0 else 0.0,
            **_roofline_estimate(fwd_bytes, fwd_flops, inf_ms, gpu_specs),
        },
        "compile": {
            "kernel_ms": round(comp_ms, 4) if comp_ms is not None else None,
            "speedup_vs_eager": round(ref_ms / comp_ms, 3) if (comp_ms and comp_ms > 0) else None,
        },
        "training_fwd_bwd": {
            "reference_ms": round(ref_train_ms, 4),
            "kernel_ms": round(train_ms, 4),
            "speedup": round(ref_train_ms / train_ms, 3) if train_ms > 0 else 0.0,
        },
    }


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_cuda = device == "cuda"
    shape = (4, 512, 4096) if is_cuda else (2, 128, 1024)
    group_size = 512 if is_cuda else 256
    dtypes = [torch.float16, torch.bfloat16] if is_cuda else [torch.float32]

    telemetry_before = _query_gpu_telemetry() if is_cuda else None
    gpu_specs = _lookup_gpu_specs(telemetry_before["gpu_name"] if telemetry_before else None)
    results = [_bench_dtype(shape, group_size, dt, device, gpu_specs) for dt in dtypes]
    telemetry_after = _query_gpu_telemetry() if is_cuda else None

    payload = {
        "op": "mamba_rms_norm_gated",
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
