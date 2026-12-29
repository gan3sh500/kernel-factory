"""PyTorch reference for Amazon-FMR/Ergo Fused Squared-ReLU + Expert RMSNorm."""

from __future__ import annotations

import torch


def reference_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference Ergo expert activation + norm: RMSNorm(ReLU(x)^2) * weight."""
    orig_dtype = x.dtype
    xf = x.float()
    a = torch.relu(xf)
    sq = a * a
    rstd = torch.rsqrt(sq.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = sq * rstd * weight.float()
    return y.to(orig_dtype)


def get_test_cases() -> list[dict]:
    return [
        {"rows": 256, "D": 1024, "dtype": "float32"},
        {"rows": 2048, "D": 2048, "dtype": "float16"},
        {"rows": 2048, "D": 2048, "dtype": "bfloat16"},
        {"rows": 2048, "D": 4096, "dtype": "bfloat16"},
    ]
