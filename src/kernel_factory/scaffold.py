"""Scaffolder for kernel-builder-compatible Hugging Face kernel projects."""

from __future__ import annotations

import re
from pathlib import Path


def _sanitize_pkg_name(op_name: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9]+", "_", op_name).strip("_").lower()
    if not name or name[0].isdigit():
        name = f"op_{name}"
    return name


def scaffold_kernel(
    op_name: str,
    output_dir: Path,
    backend: str = "triton",
    model_id: str | None = None,
    repo_id: str | None = None,
) -> Path:
    """Create a kernel-builder project with reference, verify, and bench harnesses."""
    pkg_name = _sanitize_pkg_name(op_name)
    kernel_dir = output_dir.resolve()
    kernel_dir.mkdir(parents=True, exist_ok=True)

    hub_repo = repo_id or f"your-username/{pkg_name.replace('_', '-')}"
    backend_list = '["cuda"]' if backend in {"cuda", "triton"} else f'["{backend}"]'

    # 1. build.toml (kernel-builder specification)
    build_toml = f'''[general]
name = "{pkg_name.replace('_', '-')}"
version = 1
backends = {backend_list}

[general.hub]
repo-id = "{hub_repo}"

[torch]
src = ["torch-ext/{pkg_name}"]
'''
    (kernel_dir / "build.toml").write_text(build_toml, encoding="utf-8")

    # 2. torch-ext/<pkg_name>/__init__.py
    torch_ext_dir = kernel_dir / "torch-ext" / pkg_name
    torch_ext_dir.mkdir(parents=True, exist_ok=True)

    if backend == "triton":
        kernel_impl = f'''"""Triton kernel implementation for {op_name}."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _{pkg_name}_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        # TODO: Replace with optimized {op_name} math
        tl.store(y_ptr + offsets, x, mask=mask)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def {pkg_name}_inference(x: torch.Tensor) -> torch.Tensor:
    """Inference-only entry point for {op_name} (Mode.INFERENCE)."""
    if not HAS_TRITON or not x.is_cuda:
        return x.clone()
    y = torch.empty_like(x)
    n_elements = x.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _{pkg_name}_kernel[grid](x, y, n_elements, BLOCK_SIZE=1024)
    return y


class _{pkg_name.title().replace('_', '')}Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return {pkg_name}_inference(x)

    @staticmethod
    def backward(ctx, dy: torch.Tensor) -> torch.Tensor:
        # TODO: Replace with fused backward kernel
        return dy.clone()


def {pkg_name}_training(x: torch.Tensor) -> torch.Tensor:
    """Training-ready entry point for {op_name} (Mode.TRAINING)."""
    return _{pkg_name.title().replace('_', '')}Fn.apply(x)


def {pkg_name}_compile(x: torch.Tensor) -> torch.Tensor:
    """torch.compile-friendly entry point for {op_name} (Mode.TORCH_COMPILE)."""
    return {pkg_name}_inference(x)


{pkg_name} = {pkg_name}_inference
'''
        (torch_ext_dir / "__init__.py").write_text(kernel_impl, encoding="utf-8")
    else:
        cuda_dir = kernel_dir / "csrc"
        cuda_dir.mkdir(parents=True, exist_ok=True)
        (cuda_dir / f"{pkg_name}.cu").write_text(
            f'''// CUDA kernel starter for {op_name}
#include <torch/extension.h>
#include <cuda_runtime.h>

template <typename T>
__global__ void {pkg_name}_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t n) {{
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {{
        // TODO: Replace with optimized {op_name} math
        y[idx] = x[idx];
    }}
}}
''',
            encoding="utf-8",
        )
        (torch_ext_dir / "__init__.py").write_text(
            f'''"""PyTorch extension wrapper for {op_name}."""

import torch


def {pkg_name}(x: torch.Tensor) -> torch.Tensor:
    """Forward entry point for {op_name} (replace with compiled _ops call)."""
    return x.clone()
''',
            encoding="utf-8",
        )

    # 3. reference.py
    model_comment = f"Target model: {model_id}" if model_id else "Target model: <unspecified>"
    (kernel_dir / "reference.py").write_text(
        f'''"""PyTorch reference implementation for {op_name}.

{model_comment}
"""

from __future__ import annotations

import torch


def reference_forward(x: torch.Tensor) -> torch.Tensor:
    """Reference PyTorch implementation to verify against."""
    # TODO: Paste the exact PyTorch reference forward from the target model.
    return x.clone()


def get_test_cases() -> list[tuple[tuple[int, ...], str]]:
    """Return (shape, dtype_name) test cases."""
    return [
        ((2, 128, 1024), "float32"),
        ((4, 512, 4096), "float16"),
        ((4, 512, 4096), "bfloat16"),
    ]
''',
        encoding="utf-8",
    )

    # 4. verify.py (standalone JSON-emitting accuracy harness)
    (kernel_dir / "verify.py").write_text(
        f'''"""Standalone numerical accuracy verification harness for {op_name}."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from {pkg_name} import {pkg_name} as kernel_fn
from reference import get_test_cases, reference_forward

DTYPE_MAP = {{
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = []
    all_passed = True

    for shape, dtype_name in get_test_cases():
        dtype = DTYPE_MAP[dtype_name]
        if device == "cpu" and dtype == torch.float16:
            # Skip fp16 on CPU-only smoke tests
            continue
        x = torch.randn(shape, device=device, dtype=dtype)
        ref = reference_forward(x)
        out = kernel_fn(x)
        atol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-5
        rtol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4
        max_diff = float((out - ref).abs().max().item())
        passed = bool(torch.allclose(out, ref, atol=atol, rtol=rtol))
        all_passed = all_passed and passed
        results.append(
            {{
                "shape": list(shape),
                "dtype": dtype_name,
                "device": device,
                "max_abs_diff": max_diff,
                "passed": passed,
            }}
        )

    payload = {{
        "op": "{pkg_name}",
        "device": device,
        "all_passed": all_passed,
        "cases": results,
    }}
    print(json.dumps(payload, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
''',
        encoding="utf-8",
    )

    # 5. bench.py (standalone JSON-emitting benchmark harness)
    (kernel_dir / "bench.py").write_text(
        f'''"""Standalone latency benchmark harness for {op_name}."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from {pkg_name} import {pkg_name} as kernel_fn
from reference import reference_forward


def _time_fn(fn, x: torch.Tensor, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn(x)
    if x.is_cuda:
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn(x)
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(x)
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    shape = (4, 512, 4096) if device == "cuda" else (2, 128, 1024)
    x = torch.randn(shape, device=device, dtype=dtype)

    ref_ms = _time_fn(reference_forward, x)
    kernel_ms = _time_fn(kernel_fn, x)
    speedup = ref_ms / kernel_ms if kernel_ms > 0 else 0.0

    payload = {{
        "op": "{pkg_name}",
        "device": device,
        "shape": list(shape),
        "dtype": str(dtype).replace("torch.", ""),
        "reference_ms": round(ref_ms, 4),
        "kernel_ms": round(kernel_ms, 4),
        "speedup": round(speedup, 3),
    }}
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
''',
        encoding="utf-8",
    )

    return kernel_dir
