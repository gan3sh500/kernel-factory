"""PyTorch reference for Fused 2D Axial RoPE (SigLIP-2 / Pixtral / FLUX / EVA-02 ViT & DiT)."""

from __future__ import annotations

import torch


def _rotate_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def reference_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    cos_w: torch.Tensor,
    sin_w: torch.Tensor,
    grid_h: int,
    grid_w: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Reference 2D Axial RoPE for q, k: [B, H, L, D] where L = grid_h * grid_w:
      - First half of D (D//2) rotated by (cos_h[h], sin_h[h])
      - Second half of D (D//2) rotated by (cos_w[w], sin_w[w])
    """
    orig_dtype = q.dtype
    B, H, L, D = q.shape
    D2 = D // 2
    # Broadcast axial tables to [1, 1, L, D//4]
    ch = cos_h.float().view(1, 1, grid_h, 1, D // 4).expand(1, 1, grid_h, grid_w, D // 4).reshape(1, 1, L, D // 4)
    sh = sin_h.float().view(1, 1, grid_h, 1, D // 4).expand(1, 1, grid_h, grid_w, D // 4).reshape(1, 1, L, D // 4)
    cw = cos_w.float().view(1, 1, 1, grid_w, D // 4).expand(1, 1, grid_h, grid_w, D // 4).reshape(1, 1, L, D // 4)
    sw = sin_w.float().view(1, 1, 1, grid_w, D // 4).expand(1, 1, grid_h, grid_w, D // 4).reshape(1, 1, L, D // 4)

    qf, kf = q.float(), k.float()
    qo = torch.cat([_rotate_half(qf[..., :D2], ch, sh), _rotate_half(qf[..., D2:], cw, sw)], dim=-1)
    ko = torch.cat([_rotate_half(kf[..., :D2], ch, sh), _rotate_half(kf[..., D2:], cw, sw)], dim=-1)
    return qo.to(orig_dtype), ko.to(orig_dtype)


def get_test_cases() -> list[dict]:
    return [
        {"B": 2, "H": 8, "gh": 16, "gw": 16, "D": 64, "dtype": "float32"},
        {"B": 2, "H": 16, "gh": 32, "gw": 32, "D": 64, "dtype": "float16"},
        {"B": 2, "H": 16, "gh": 32, "gw": 32, "D": 64, "dtype": "bfloat16"},
        {"B": 2, "H": 24, "gh": 64, "gw": 64, "D": 128, "dtype": "bfloat16"},
    ]
