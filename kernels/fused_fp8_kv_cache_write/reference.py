"""PyTorch reference for Fused FP8 KV-Cache Quantize & Write (Halves KV-Cache VRAM in transformers)."""

from __future__ import annotations

import torch

FP8_MAX = 448.0


def reference_forward(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    slot_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Reference per-token-head FP8 E4M3 quantization + scatter into KV cache:
      k, v:           [B, H, L_new, D] (bf16/fp16/fp32)
      k_cache, v_cache: [B, H, MAX_L, D] (float8_e4m3fn)
      k_scales, v_scales: [B, H, MAX_L] (float32)
      slot_indices:   [L_new] (int64/int32)
    """
    kf = k.float()
    vf = v.float()
    ks = kf.abs().amax(dim=-1).clamp(min=1e-12) / FP8_MAX
    vs = vf.abs().amax(dim=-1).clamp(min=1e-12) / FP8_MAX
    kq = (kf / ks.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    vq = (vf / vs.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)

    idx = slot_indices.long()
    k_cache[:, :, idx, :] = kq
    v_cache[:, :, idx, :] = vq
    k_scales[:, :, idx] = ks
    v_scales[:, :, idx] = vs
    return k_cache, v_cache, k_scales, v_scales


def get_test_cases() -> list[dict]:
    return [
        {"B": 2, "H": 8, "L_new": 64, "MAX_L": 512, "D": 128, "dtype": "float32"},
        {"B": 4, "H": 8, "L_new": 512, "MAX_L": 2048, "D": 128, "dtype": "float16"},
        {"B": 4, "H": 8, "L_new": 512, "MAX_L": 2048, "D": 128, "dtype": "bfloat16"},
        {"B": 1, "H": 8, "L_new": 1, "MAX_L": 4096, "D": 128, "dtype": "bfloat16"},
    ]
