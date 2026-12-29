"""PyTorch reference for Fused MLA Decoupled RoPE + Concat (DeepSeek-V3 / V3.2 / R1 / Kimi-K2)."""

from __future__ import annotations

import torch


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    dt = x.dtype
    xf = x.to(torch.float32)
    h = xf.shape[-1] // 2
    x1, x2 = xf[..., :h], xf[..., h:]
    c = cos.to(torch.float32)[None, :, None, :]
    s = sin.to(torch.float32)[None, :, None, :]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(dt)


def reference_forward(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference DeepSeek MLA Q/K assembly: RoPE(q_pe), RoPE(k_pe), broadcast k_pe, cat([nope, pe]).

    Args:
        q_nope: (B, L, H, D_nope)
        q_pe:   (B, L, H, D_pe)
        k_nope: (B, L, H, D_nope)
        k_pe:   (B, L, 1, D_pe)  # shared MQA positional key in MLA!
        cos, sin: (L, D_pe // 2)
    """
    H = q_nope.shape[2]
    q_pe_rot = _apply_rope(q_pe, cos, sin)
    k_pe_rot = _apply_rope(k_pe, cos, sin).expand(-1, -1, H, -1)
    q_out = torch.cat([q_nope, q_pe_rot], dim=-1)
    k_out = torch.cat([k_nope, k_pe_rot], dim=-1)
    return q_out, k_out


def get_test_cases() -> list[dict]:
    return [
        {"B": 2, "L": 128, "H": 16, "D_nope": 128, "D_pe": 64, "dtype": "float32"},
        {"B": 2, "L": 512, "H": 32, "D_nope": 128, "D_pe": 64, "dtype": "float16"},
        {"B": 2, "L": 512, "H": 32, "D_nope": 128, "D_pe": 64, "dtype": "bfloat16"},
    ]
