"""PyTorch reference for Fused AdaLN-Zero (DiT / Flux / Wan2.2 / LTX-2.5 / Qwen-Image-2.1)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def reference_forward(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference AdaLN-Zero: LayerNorm(x, elementwise_affine=False) * (1 + scale) + shift.

    Args:
        x: (B, L, D)
        scale: (B, D)
        shift: (B, D)
    """
    orig_dtype = x.dtype
    xf = x.to(torch.float32)
    sf = scale.to(torch.float32)[:, None, :]
    shf = shift.to(torch.float32)[:, None, :]
    normed = F.layer_norm(xf, (xf.shape[-1],), eps=eps)
    out = normed * (1.0 + sf) + shf
    return out.to(orig_dtype)


def get_test_cases() -> list[dict]:
    return [
        {"B": 2, "L": 256, "D": 1024, "dtype": "float32"},
        {"B": 2, "L": 1024, "D": 3072, "dtype": "float16"},
        {"B": 2, "L": 1024, "D": 3072, "dtype": "bfloat16"},
        {"B": 1, "L": 4096, "D": 3072, "dtype": "bfloat16"},
    ]
