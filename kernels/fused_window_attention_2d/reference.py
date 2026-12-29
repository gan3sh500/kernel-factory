"""PyTorch reference for 2D Window-Partitioned Attention (SAM 2 Hiera / Florence-2 DaViT)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def reference_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_size: int = 8,
) -> torch.Tensor:
    """Reference 2D window attention: window_partition -> attention -> window_unpartition.

    Args:
        q, k, v: (B, H_img, W_img, num_heads, D)
    """
    B, H_img, W_img, n_heads, D = q.shape
    nh, nw = H_img // window_size, W_img // window_size
    ws = window_size

    def _partition(x: torch.Tensor) -> torch.Tensor:
        # (B, nh, ws, nw, ws, n_heads, D) -> (B * nh * nw, n_heads, ws*ws, D)
        return (
            x.view(B, nh, ws, nw, ws, n_heads, D)
            .permute(0, 1, 3, 5, 2, 4, 6)
            .contiguous()
            .view(B * nh * nw, n_heads, ws * ws, D)
        )

    qw, kw, vw = _partition(q), _partition(k), _partition(v)
    scale = 1.0 / math.sqrt(D)
    scores = torch.matmul(qw.to(torch.float32), kw.to(torch.float32).transpose(-2, -1)) * scale
    probs = F.softmax(scores, dim=-1)
    ow = torch.matmul(probs, vw.to(torch.float32)).to(q.dtype)

    # window_unpartition -> (B, H_img, W_img, n_heads, D)
    return (
        ow.view(B, nh, nw, n_heads, ws, ws, D)
        .permute(0, 1, 4, 2, 5, 3, 6)
        .contiguous()
        .view(B, H_img, W_img, n_heads, D)
    )


def get_test_cases() -> list[dict]:
    return [
        {"B": 2, "H_img": 32, "W_img": 32, "n_heads": 4, "D": 64, "window_size": 8, "dtype": "float32"},
        {"B": 2, "H_img": 64, "W_img": 64, "n_heads": 8, "D": 64, "window_size": 8, "dtype": "float16"},
        {"B": 2, "H_img": 64, "W_img": 64, "n_heads": 8, "D": 64, "window_size": 8, "dtype": "bfloat16"},
        {"B": 1, "H_img": 64, "W_img": 64, "n_heads": 12, "D": 64, "window_size": 8, "dtype": "bfloat16"},
    ]
