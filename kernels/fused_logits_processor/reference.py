"""PyTorch reference for Fused Logits Processor (Temperature + Repetition/Frequency Penalty for generate())."""

from __future__ import annotations

import torch


def reference_forward(
    logits: torch.Tensor,
    token_counts: torch.Tensor,
    temperature: float = 0.7,
    rep_penalty: float = 1.15,
    freq_penalty: float = 0.1,
) -> torch.Tensor:
    """
    Reference fused logits processor over [B, V]:
      1. If token_counts[b, v] > 0: apply repetition_penalty (score < 0 ? score * rp : score / rp)
         and subtract freq_penalty * token_counts[b, v]
      2. Scale by 1 / temperature
    """
    orig_dtype = logits.dtype
    x = logits.float()
    c = token_counts.float()
    seen = c > 0
    penalized = torch.where(x < 0, x * rep_penalty, x / rep_penalty)
    x = torch.where(seen, penalized - freq_penalty * c, x)
    x = x / temperature
    return x.to(orig_dtype)


def get_test_cases() -> list[dict]:
    return [
        {"B": 4, "V": 32768, "dtype": "float32"},
        {"B": 8, "V": 128256, "dtype": "float16"},
        {"B": 8, "V": 128256, "dtype": "bfloat16"},
        {"B": 16, "V": 152064, "dtype": "bfloat16"},
    ]
