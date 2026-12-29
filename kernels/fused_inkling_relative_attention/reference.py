"""PyTorch reference for Inkling / Inkling-2 Fused Relative Attention with Learned Sinks."""

from __future__ import annotations

import math

import torch


def reference_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_bias: torch.Tensor,
    slopes: torch.Tensor,
    sink_logits: torch.Tensor,
) -> torch.Tensor:
    """
    Reference causal Relative Attention + Learned Sinks:
      S[b, h, i, j] = (q_i . k_j) / sqrt(D) + slopes[h] * (j - i) + rel_bias[b, h, j]   (for j <= i)
      softmax denominator includes exp(sink_logits[h]) with 0 value contribution.
    """
    orig_dtype = q.dtype
    B, H, L, D = q.shape
    scale = 1.0 / math.sqrt(D)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale

    pos = torch.arange(L, device=q.device, dtype=torch.float32)
    dist = pos[None, :] - pos[:, None]  # j - i (<= 0 for causal)
    scores = scores + slopes.float().view(1, H, 1, 1) * dist.view(1, 1, L, L)
    scores = scores + rel_bias.float().view(B, H, 1, L)

    causal_mask = torch.triu(torch.ones((L, L), device=q.device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal_mask.view(1, 1, L, L), float("-inf"))

    # Append learned sink logit to softmax denominator (value = 0)
    sink = sink_logits.float().view(1, H, 1, 1).expand(B, H, L, 1)
    logits_with_sink = torch.cat([scores, sink], dim=-1)
    probs = torch.softmax(logits_with_sink, dim=-1)[..., :-1]
    out = torch.matmul(probs, v.float())
    return out.to(orig_dtype)


def get_test_cases() -> list[dict]:
    return [
        {"B": 2, "H": 4, "L": 128, "D": 64, "dtype": "float32"},
        {"B": 2, "H": 8, "L": 256, "D": 64, "dtype": "float16"},
        {"B": 2, "H": 8, "L": 256, "D": 64, "dtype": "bfloat16"},
        {"B": 2, "H": 8, "L": 256, "D": 128, "dtype": "bfloat16"},
    ]
