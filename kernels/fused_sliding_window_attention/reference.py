"""PyTorch reference for Causal Sliding-Window FlashAttention (Gemma-4 / gpt-oss-20b / Mistral)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def reference_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_size: int = 512,
) -> torch.Tensor:
    """Reference causal sliding-window attention: attends to [t - window_size + 1, t]."""
    orig_dtype = q.dtype
    qf, kf, vf = q.to(torch.float32), k.to(torch.float32), v.to(torch.float32)
    L = qf.shape[-2]
    scale = 1.0 / math.sqrt(qf.shape[-1])
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    row = torch.arange(L, device=q.device)[:, None]
    col = torch.arange(L, device=q.device)[None, :]
    valid = (col <= row) & ((row - col) < window_size)
    scores = scores.masked_fill(~valid, float("-inf"))
    return torch.matmul(F.softmax(scores, dim=-1), vf).to(orig_dtype)


def get_test_cases() -> list[dict]:
    return [
        {"B": 2, "H": 4, "L": 256, "D": 64, "window_size": 128, "dtype": "float32"},
        {"B": 2, "H": 8, "L": 512, "D": 64, "window_size": 128, "dtype": "float16"},
        {"B": 2, "H": 8, "L": 512, "D": 64, "window_size": 128, "dtype": "bfloat16"},
        {"B": 2, "H": 8, "L": 512, "D": 128, "window_size": 256, "dtype": "bfloat16"},
    ]
