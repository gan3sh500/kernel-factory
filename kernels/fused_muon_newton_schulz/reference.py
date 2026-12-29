"""PyTorch reference for Fused Muon Newton-Schulz Orthogonalization (Kimi-K2 / Moonlight / Modded-NanoGPT)."""

from __future__ import annotations

import torch


def reference_forward(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Reference 5-step quintic Newton-Schulz orthogonalization (Muon optimizer)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_dtype = G.dtype
    X = G.to(torch.bfloat16) if G.dtype == torch.bfloat16 else G
    transposed = False
    if X.shape[-2] > X.shape[-1]:
        X = X.transpose(-2, -1)
        transposed = True
    X = X / (X.float().norm() + eps).to(X.dtype)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(orig_dtype)


def get_test_cases() -> list[dict]:
    return [
        {"M": 256, "N": 256, "steps": 5, "dtype": "float32"},
        {"M": 512, "N": 1024, "steps": 5, "dtype": "float16"},
        {"M": 512, "N": 1024, "steps": 5, "dtype": "bfloat16"},
        {"M": 1024, "N": 512, "steps": 5, "dtype": "bfloat16"},
    ]
