"""PyTorch reference for Fused Gated Attention Output + RMSNorm (Qwen3.5 Gated Attention)."""

from __future__ import annotations

import torch


def reference_forward(
    o: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference: RMSNorm(o) * sigmoid(gate) (Qwen3.5 Gated Attention output gate)."""
    orig_dtype = o.dtype
    of = o.to(torch.float32)
    gf = gate.to(torch.float32)
    wf = weight.to(torch.float32)
    rstd = torch.rsqrt(of.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = (of * rstd * wf) * torch.sigmoid(gf)
    return out.to(orig_dtype)


def get_test_cases() -> list[dict]:
    return [
        {"shape": (2, 128, 1024), "dtype": "float32"},
        {"shape": (4, 512, 4096), "dtype": "float16"},
        {"shape": (4, 512, 4096), "dtype": "bfloat16"},
        {"shape": (1, 1, 4096), "dtype": "bfloat16"},
    ]
