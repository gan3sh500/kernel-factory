"""PyTorch reference for Fused QK-RMSNorm + RoPE (Qwen3 / Gemma3 / SmolLM3)."""

from __future__ import annotations

import torch


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    var = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    return (x_fp32 * torch.rsqrt(var + eps) * weight.to(torch.float32)).to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, L, H, D), cos/sin: (L, D//2)
    dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    half = x_fp32.shape[-1] // 2
    x1, x2 = x_fp32[..., :half], x_fp32[..., half:]
    c = cos.to(torch.float32)[None, :, None, :]
    s = sin.to(torch.float32)[None, :, None, :]
    out = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
    return out.to(dtype)


def reference_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference QK-RMSNorm followed by RoPE (half-split convention)."""
    q_out = _apply_rope(_rms_norm(q, q_weight, eps), cos, sin)
    k_out = _apply_rope(_rms_norm(k, k_weight, eps), cos, sin)
    return q_out, k_out


def get_test_cases() -> list[dict]:
    """Return realistic Qwen3 / Gemma3 GQA test cases."""
    return [
        {"B": 2, "L": 128, "H_q": 16, "H_k": 4, "D": 128, "dtype": "float32"},
        {"B": 4, "L": 512, "H_q": 32, "H_k": 8, "D": 128, "dtype": "float16"},
        {"B": 4, "L": 512, "H_q": 32, "H_k": 8, "D": 128, "dtype": "bfloat16"},
        {"B": 1, "L": 1, "H_q": 32, "H_k": 8, "D": 128, "dtype": "bfloat16"},
    ]
