"""PyTorch reference for Fused W4A16 (4-bit Packed Weight Dequant + GEMM) for QLoRA / Quantized Decode."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def pack_w4_symmetric(w: torch.Tensor, group_size: int = 128):
    """Quantize w [N, K] into packed uint8 qweight [N, K//2] (2 nibbles/byte, signed [-8, 7] + 8) and scales [N, K//G]."""
    N, K = w.shape
    assert K % group_size == 0 and K % 2 == 0
    wf = w.float().view(N, K // group_size, group_size)
    max_abs = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scales = (max_abs / 7.0).squeeze(-1).to(w.dtype).contiguous()
    q = torch.round(wf / (max_abs / 7.0)).clamp(-8, 7).to(torch.int32) + 8  # [0, 15]
    q = q.view(N, K // 2, 2)
    packed = ((q[..., 0] & 0xF) | ((q[..., 1] & 0xF) << 4)).to(torch.uint8).contiguous()
    return packed, scales


def dequant_w4_reference(qweight: torch.Tensor, scales: torch.Tensor, group_size: int = 128, dtype=torch.bfloat16) -> torch.Tensor:
    N, half_K = qweight.shape
    K = half_K * 2
    lo = (qweight & 0xF).to(torch.int32) - 8
    hi = ((qweight >> 4) & 0xF).to(torch.int32) - 8
    q = torch.stack([lo, hi], dim=-1).view(N, K // group_size, group_size)
    w = (q.float() * scales.float().unsqueeze(-1)).view(N, K)
    return w.to(dtype)


def reference_forward(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Eager PyTorch reference: dequantize full weight matrix to HBM then F.linear."""
    w = dequant_w4_reference(qweight, scales, group_size, dtype=x.dtype)
    return F.linear(x, w)


def get_test_cases() -> list[dict]:
    return [
        {"M": 32, "K": 512, "N": 512, "group_size": 128, "dtype": "float32"},
        {"M": 64, "K": 1024, "N": 1024, "group_size": 128, "dtype": "float16"},
        {"M": 64, "K": 1024, "N": 1024, "group_size": 128, "dtype": "bfloat16"},
        {"M": 1, "K": 4096, "N": 4096, "group_size": 128, "dtype": "bfloat16"},
    ]
