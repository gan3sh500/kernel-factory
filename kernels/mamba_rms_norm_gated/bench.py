"""Standalone latency, roofline (GB/s, MACs), and GPU telemetry benchmark for mamba_rms_norm_gated."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from mamba_rms_norm_gated import mamba_rms_norm_gated as kernel_fn
from reference import reference_forward


def _query_gpu_telemetry() -> dict | None:
    """Query current GPU clocks, power draw, and temperature via nvidia-smi."""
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


def _time_fn(fn, warmup: int = 20, iters: int = 100, is_cuda: bool = False) -> float:
    for _ in range(warmup):
        fn()
    if is_cuda:
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _bench_dtype(shape: tuple[int, ...], group_size: int, dtype: torch.dtype, device: str) -> dict:
    is_cuda = device == "cuda"
    x = torch.randn(shape, device=device, dtype=dtype)
    weight = torch.randn(shape[-1], device=device, dtype=dtype)
    gate = torch.randn(shape, device=device, dtype=dtype)

    n_elems = x.numel()
    elem_bytes = x.element_size()
    # Minimum HBM traffic: read x, read gate, write y (+ negligible weight)
    bytes_moved = (3 * n_elems + shape[-1]) * elem_bytes
    # Approx MACs per element: silu (~2) + gate mul (1) + square (1) + norm*w (2) ~= 6 ops (~3 MACs)
    est_macs = 3 * n_elems

    ref_ms = _time_fn(
        lambda: reference_forward(x, weight, gate=gate, group_size=group_size),
        is_cuda=is_cuda,
    )

    compiled_ms = None
    if is_cuda and hasattr(torch, "compile"):
        try:
            compiled_ref = torch.compile(reference_forward)
            compiled_ms = _time_fn(
                lambda: compiled_ref(x, weight, gate=gate, group_size=group_size),
                warmup=15,
                iters=100,
                is_cuda=True,
            )
        except Exception:
            compiled_ms = None

    kernel_ms = _time_fn(
        lambda: kernel_fn(x, weight, gate=gate, group_size=group_size),
        is_cuda=is_cuda,
    )

    achieved_gbps = (bytes_moved / 1e9) / (kernel_ms / 1e3) if kernel_ms > 0 else 0.0
    achieved_gmacs_s = (est_macs / 1e9) / (kernel_ms / 1e3) if kernel_ms > 0 else 0.0

    return {
        "dtype": str(dtype).replace("torch.", ""),
        "shape": list(shape),
        "group_size": group_size,
        "bytes_moved_mb": round(bytes_moved / 1e6, 2),
        "est_macs_m": round(est_macs / 1e6, 2),
        "reference_ms": round(ref_ms, 4),
        "compiled_ms": round(compiled_ms, 4) if compiled_ms is not None else None,
        "kernel_ms": round(kernel_ms, 4),
        "speedup_vs_eager": round(ref_ms / kernel_ms, 3) if kernel_ms > 0 else 0.0,
        "speedup_vs_compile": round(compiled_ms / kernel_ms, 3) if (compiled_ms and kernel_ms > 0) else None,
        "achieved_gbps": round(achieved_gbps, 2),
        "achieved_gmacs_per_s": round(achieved_gmacs_s, 2),
    }


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_cuda = device == "cuda"
    shape = (4, 512, 4096) if is_cuda else (2, 128, 1024)
    group_size = 512 if is_cuda else 256
    dtypes = [torch.float16, torch.bfloat16] if is_cuda else [torch.float32]

    telemetry_before = _query_gpu_telemetry() if is_cuda else None
    results = [_bench_dtype(shape, group_size, dt, device) for dt in dtypes]
    telemetry_after = _query_gpu_telemetry() if is_cuda else None

    payload = {
        "op": "mamba_rms_norm_gated",
        "device": device,
        "telemetry_before": telemetry_before,
        "telemetry_after": telemetry_after,
        "benchmarks": results,
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
