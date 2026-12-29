"""PyTorch reference for FlashAttention with Logit Soft-Capping (Gemma-2 / Gemma-3 / Gemma-4)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def reference_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softcap: float = 50.0,
    causal: bool = True,
) -> torch.Tensor:
    """Reference attention with tanh logit soft-capping."""
    orig_dtype = q.dtype
    qf, kf, vf = q.to(torch.float32), k.to(torch.float32), v.to(torch.float32)
    L = qf.shape[-2]
    scale = 1.0 / math.sqrt(qf.shape[-1])
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    if softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)
    if causal:
        mask = torch.triu(torch.ones((L, L), device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    probs = F.softmax(scores, dim=-1)
    return torch.matmul(probs, vf).to(orig_dtype)


def get_test_cases() -> list[dict]:
    return [
        {"B": 2, "H": 4, "L": 128, "D": 64, "softcap": 50.0, "dtype": "float32"},
        {"B": 2, "H": 8, "L": 256, "D": 64, "softcap": 50.0, "dtype": "float16"},
        {"B": 2, "H": 8, "L": 256, "D": 64, "softcap": 50.0, "dtype": "bfloat16"},
        {"B": 2, "H": 8, "L": 256, "D": 128, "softcap": 30.0, "dtype": "bfloat16"},
    ]
