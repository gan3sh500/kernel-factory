"""PyTorch reference for Fused Flow-Matching Velocity Loss (FLUX / Wan2.1 / LTX-2.5 / SD3.5 Training)."""

from __future__ import annotations

import torch


def reference_forward(
    v_pred: torch.Tensor,
    x0: torch.Tensor,
    noise: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Reference rectified-flow velocity loss: per-sample mean(weights[b] * (v_pred - (noise - x0))^2)."""
    target = noise.float() - x0.float()
    diff = v_pred.float() - target
    w = weights.float().view(-1, *([1] * (v_pred.ndim - 1)))
    return (w * diff * diff).mean()


def get_test_cases() -> list[dict]:
    return [
        {"shape": (2, 16, 32, 32), "dtype": "float32"},
        {"shape": (2, 16, 64, 64), "dtype": "float16"},
        {"shape": (2, 16, 64, 64), "dtype": "bfloat16"},
        {"shape": (1, 16, 16, 64, 64), "dtype": "bfloat16"},
    ]
