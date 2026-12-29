"""PyTorch reference for Fused 3D Spatial-Temporal GroupNorm + SiLU (Wan2.1/2.2 / LTX-2.5 / HunyuanVideo VAEs)."""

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
    """Reference 3D Video VAE GroupNorm + SiLU for x: [B, C, T, H, W]."""
    orig_dtype = x.dtype
    y = F.group_norm(x.float(), num_groups, weight.float(), bias.float(), eps)
    return F.silu(y).to(orig_dtype)


def get_test_cases() -> list[dict]:
    return [
        {"B": 1, "C": 64, "T": 4, "H": 16, "W": 16, "num_groups": 32, "dtype": "float32"},
        {"B": 1, "C": 128, "T": 8, "H": 32, "W": 32, "num_groups": 32, "dtype": "float16"},
        {"B": 1, "C": 128, "T": 8, "H": 32, "W": 32, "num_groups": 32, "dtype": "bfloat16"},
        {"B": 1, "C": 256, "T": 8, "H": 64, "W": 64, "num_groups": 32, "dtype": "bfloat16"},
    ]
