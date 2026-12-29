"""PyTorch reference for Fused 3D Spatio-Temporal Window Attention (Wan2.1/2.2 / LTX-2.5 / HunyuanVideo DiTs)."""

from __future__ import annotations

import math

import torch


def reference_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    win_t: int = 4,
    win_h: int = 4,
    win_w: int = 4,
) -> torch.Tensor:
    """Eager 3D window attention: 6D reshape + permute + contiguous + SDPA + inverse permute."""
    orig_dtype = q.dtype
    B, H, T, Hp, Wp, D = q.shape
    nT, nH, nW = T // win_t, Hp // win_h, Wp // win_w
    vol = win_t * win_h * win_w

    def partition(x):
        return (
            x.view(B, H, nT, win_t, nH, win_h, nW, win_w, D)
            .permute(0, 1, 2, 4, 6, 3, 5, 7, 8)
            .contiguous()
            .view(B * H * nT * nH * nW, vol, D)
        )

    qw, kw, vw = partition(q).float(), partition(k).float(), partition(v).float()
    scores = torch.matmul(qw, kw.transpose(-2, -1)) * (1.0 / math.sqrt(D))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, vw)
    out = (
        out.view(B, H, nT, nH, nW, win_t, win_h, win_w, D)
        .permute(0, 1, 2, 5, 3, 6, 4, 7, 8)
        .contiguous()
        .view(B, H, T, Hp, Wp, D)
    )
    return out.to(orig_dtype)


def get_test_cases() -> list[dict]:
    return [
        {"B": 1, "H": 4, "T": 8, "Hp": 8, "Wp": 8, "D": 64, "wt": 4, "wh": 4, "ww": 4, "dtype": "float32"},
        {"B": 1, "H": 8, "T": 8, "Hp": 16, "Wp": 16, "D": 64, "wt": 4, "wh": 4, "ww": 4, "dtype": "float16"},
        {"B": 1, "H": 8, "T": 8, "Hp": 16, "Wp": 16, "D": 64, "wt": 4, "wh": 4, "ww": 4, "dtype": "bfloat16"},
        {"B": 1, "H": 8, "T": 8, "Hp": 16, "Wp": 16, "D": 128, "wt": 2, "wh": 4, "ww": 4, "dtype": "bfloat16"},
    ]
