"""Standalone latency benchmark harness for mamba_rms_norm_gated."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from mamba_rms_norm_gated import mamba_rms_norm_gated as kernel_fn
from reference import reference_forward


def _time_fn(fn, warmup: int = 10, iters: int = 50, is_cuda: bool = False) -> float:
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


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_cuda = device == "cuda"
    dtype = torch.bfloat16 if is_cuda else torch.float32
    shape = (4, 512, 4096) if is_cuda else (2, 128, 1024)
    group_size = 512 if is_cuda else 256

    x = torch.randn(shape, device=device, dtype=dtype)
    weight = torch.randn(shape[-1], device=device, dtype=dtype)
    gate = torch.randn(shape, device=device, dtype=dtype)

    ref_ms = _time_fn(lambda: reference_forward(x, weight, gate=gate, group_size=group_size), is_cuda=is_cuda)
    kernel_ms = _time_fn(lambda: kernel_fn(x, weight, gate=gate, group_size=group_size), is_cuda=is_cuda)
    speedup = ref_ms / kernel_ms if kernel_ms > 0 else 0.0

    payload = {
        "op": "mamba_rms_norm_gated",
        "device": device,
        "shape": list(shape),
        "group_size": group_size,
        "dtype": str(dtype).replace("torch.", ""),
        "reference_ms": round(ref_ms, 4),
        "kernel_ms": round(kernel_ms, 4),
        "speedup": round(speedup, 3),
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
