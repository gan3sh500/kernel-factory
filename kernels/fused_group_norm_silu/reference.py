"""PyTorch reference for Fused GroupNorm + SiLU (VAE Decoder: Flux / SDXL / Wan2.2 / LTX-2.5 / Qwen-Image-2.1)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def reference_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference: F.silu(F.group_norm(x, num_groups, weight, bias, eps))."""
    orig_dtype = x.dtype
    gn = F.group_norm(x.to(torch.float32), num_groups, weight.to(torch.float32), bias.to(torch.float32), eps=eps)
    return F.silu(gn).to(orig_dtype)


def get_test_cases() -> list[dict]:
    return [
        {"B": 2, "C": 64, "H": 32, "W": 32, "num_groups": 32, "dtype": "float32"},
        {"B": 1, "C": 256, "H": 64, "W": 64, "num_groups": 32, "dtype": "float16"},
        {"B": 1, "C": 256, "H": 64, "W": 64, "num_groups": 32, "dtype": "bfloat16"},
        {"B": 1, "C": 512, "H": 64, "W": 64, "num_groups": 32, "dtype": "bfloat16"},
    ]
