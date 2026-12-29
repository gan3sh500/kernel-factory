"""PyTorch reference for Fused 3D Multimodal RoPE (Qwen4-VL / Qwen3-VL / LTX-2.5 / Wan2.2)."""

from __future__ import annotations

import torch


def reference_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mrope_section: tuple[int, int, int] = (16, 24, 24),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference 3D M-RoPE.

    Args:
        q: (B, L, H_q, D)
        k: (B, L, H_k, D)
        cos, sin: (3, B, L, D // 2) for (T, H, W) axes
        mrope_section: (s_t, s_h, s_w) summing to D // 2
    """
    s0, s1, s2 = mrope_section
    c = torch.cat(
        [
            cos[0, :, :, :s0],
            cos[1, :, :, s0 : s0 + s1],
            cos[2, :, :, s0 + s1 : s0 + s1 + s2],
        ],
        dim=-1,
    ).to(torch.float32)[:, :, None, :]
    s = torch.cat(
        [
            sin[0, :, :, :s0],
            sin[1, :, :, s0 : s0 + s1],
            sin[2, :, :, s0 + s1 : s0 + s1 + s2],
        ],
        dim=-1,
    ).to(torch.float32)[:, :, None, :]

    def _rot(x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        xf = x.to(torch.float32)
        half = xf.shape[-1] // 2
        x1, x2 = xf[..., :half], xf[..., half:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(dt)

    return _rot(q), _rot(k)


def get_test_cases() -> list[dict]:
    return [
        {"B": 2, "L": 128, "H_q": 16, "H_k": 4, "D": 128, "section": (16, 24, 24), "dtype": "float32"},
        {"B": 2, "L": 512, "H_q": 32, "H_k": 8, "D": 128, "section": (16, 24, 24), "dtype": "float16"},
        {"B": 2, "L": 512, "H_q": 32, "H_k": 8, "D": 128, "section": (16, 24, 24), "dtype": "bfloat16"},
    ]
