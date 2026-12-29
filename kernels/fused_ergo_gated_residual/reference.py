"""PyTorch reference for Amazon-FMR/Ergo Fused Gated FP32 Residual + RMSNorm."""

from __future__ import annotations

import torch


def reference_forward(
    x: torch.Tensor,
    residual_fp32: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference Ergo gated FP32 residual: residual_fp32 + sigmoid(gate) * RMSNorm(x) * weight -> float32."""
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = xf * rstd * weight.float()
    return residual_fp32.float() + torch.sigmoid(gate.float()) * normed


def get_test_cases() -> list[dict]:
    return [
        {"rows": 256, "D": 1024, "dtype": "float32"},
        {"rows": 2048, "D": 4096, "dtype": "float16"},
        {"rows": 2048, "D": 4096, "dtype": "bfloat16"},
        {"rows": 1, "D": 4096, "dtype": "bfloat16"},
    ]
