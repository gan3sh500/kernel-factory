"""PyTorch reference for Fused Top-K + Top-P (Nucleus) + Gumbel-Max Sampling (transformers generate())."""

from __future__ import annotations

import torch


def reference_forward(
    logits: torch.Tensor,
    uniform_noise: torch.Tensor,
    temperature: float = 0.8,
    top_k: int = 64,
    top_p: float = 0.9,
) -> torch.Tensor:
    """
    Reference eager transformers-style sampling:
      1. Scale by 1 / temperature
      2. Full-vocab sort (what transformers TopPLogitsWarper does!)
      3. Top-K + Top-P nucleus mask
      4. Renormalize + Gumbel-max sample using uniform_noise [B, top_k]
    """
    scaled = logits.float() / temperature
    sorted_vals, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
    # Keep top_k
    vals = sorted_vals[:, :top_k]
    idx = sorted_idx[:, :top_k]
    probs = torch.softmax(vals, dim=-1)
    cum_probs = torch.cumsum(probs, dim=-1)
    # Standard nucleus mask: keep first token that crosses top_p
    keep = (cum_probs - probs) < top_p
    keep[:, 0] = True
    masked_vals = vals.masked_fill(~keep, float("-inf"))
    # Gumbel-max trick: argmax(log_softmax(masked_vals) - log(-log(u)))
    gumbel = -torch.log(-torch.log(uniform_noise.float().clamp(1e-7, 1.0 - 1e-7)))
    best_pos = (masked_vals + gumbel).argmax(dim=-1, keepdim=True)
    return idx.gather(-1, best_pos).squeeze(-1)


def get_test_cases() -> list[dict]:
    return [
        {"B": 4, "V": 32768, "top_k": 64, "dtype": "float32"},
        {"B": 8, "V": 128256, "top_k": 64, "dtype": "float16"},
        {"B": 8, "V": 128256, "top_k": 64, "dtype": "bfloat16"},
        {"B": 16, "V": 152064, "top_k": 128, "dtype": "bfloat16"},
    ]
