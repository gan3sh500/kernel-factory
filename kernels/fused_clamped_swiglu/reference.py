"""PyTorch reference for Fused Clamped SwiGLU (openai/gpt-oss-20b / gpt-oss-120b)."""

from __future__ import annotations

import torch


def reference_forward(
    gate: torch.Tensor,
    up: torch.Tensor,
    alpha: float = 1.702,
    limit: float = 7.0,
) -> torch.Tensor:
    """Reference gpt-oss clamped SwiGLU: clamp(g, max=limit) * sigmoid(alpha * clamp(g, max=limit)) * (clamp(u, -limit, limit) + 1)."""
    orig_dtype = gate.dtype
    g = gate.to(torch.float32).clamp(max=limit)
    u = up.to(torch.float32).clamp(min=-limit, max=limit)
    glu = g * torch.sigmoid(alpha * g)
    return (glu * (u + 1.0)).to(orig_dtype)


def get_test_cases() -> list[dict]:
    return [
        {"shape": (2, 128, 2880), "dtype": "float32"},
        {"shape": (4, 512, 2880), "dtype": "float16"},
        {"shape": (4, 512, 2880), "dtype": "bfloat16"},
        {"shape": (4, 512, 8192), "dtype": "bfloat16"},
    ]
