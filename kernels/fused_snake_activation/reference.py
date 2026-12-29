"""PyTorch reference for Fused Snake / SnakeBeta Activation (BigVGAN / DAC / EnCodec / Audio Codecs)."""

from __future__ import annotations

import torch


def reference_forward(
    x: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    eps: float = 1e-9,
) -> torch.Tensor:
    """Reference SnakeBeta: y = x + (1 / (beta + eps)) * sin^2(alpha * x) for x: [B, C, T], alpha/beta: [C]."""
    orig_dtype = x.dtype
    xf = x.float()
    af = alpha.float().view(1, -1, 1)
    bf = beta.float().view(1, -1, 1)
    s = torch.sin(af * xf)
    y = xf + (s * s) / (bf + eps)
    return y.to(orig_dtype)


def get_test_cases() -> list[dict]:
    return [
        {"B": 2, "C": 64, "T": 1024, "dtype": "float32"},
        {"B": 2, "C": 256, "T": 4096, "dtype": "float16"},
        {"B": 2, "C": 256, "T": 4096, "dtype": "bfloat16"},
        {"B": 1, "C": 512, "T": 16384, "dtype": "bfloat16"},
    ]
