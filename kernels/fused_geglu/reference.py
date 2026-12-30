"""PyTorch reference for Fused GeGLU (Gemma-2/3/4 / FLUX / SD3.5 / T5)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def reference_forward(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Reference GeGLU (tanh approximation): gelu(gate, approximate='tanh') * up."""
    orig_dtype = gate.dtype
    y = F.gelu(gate.float(), approximate="tanh") * up.float()
    return y.to(orig_dtype)


def get_test_cases() -> list[dict]:
    return [
        {"shape": (2, 128, 2048), "dtype": "float32"},
        {"shape": (4, 512, 4096), "dtype": "float16"},
        {"shape": (4, 512, 4096), "dtype": "bfloat16"},
        {"shape": (2, 2048, 9216), "dtype": "bfloat16"},
    ]
