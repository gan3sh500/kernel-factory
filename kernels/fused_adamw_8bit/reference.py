"""PyTorch reference for Fused Block-Wise 8-Bit AdamW Optimizer (4x Less Optimizer VRAM)."""

from __future__ import annotations

import torch


def reference_forward(
    param: torch.Tensor,
    grad: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    v_q: torch.Tensor,
    v_scale: torch.Tensor,
    step: int = 1,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    block_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference block-wise 8-bit AdamW update (modifies param, m_q, m_scale, v_q, v_scale in-place)."""
    n = param.numel()
    n_blocks = n // block_size
    p = param.float().view(n_blocks, block_size)
    g = grad.float().view(n_blocks, block_size)

    m = m_q.float().view(n_blocks, block_size) * m_scale.float().unsqueeze(-1)
    v = v_q.float().view(n_blocks, block_size) * v_scale.float().unsqueeze(-1)

    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * (g * g)

    bc1 = 1.0 - (beta1 ** step)
    bc2 = 1.0 - (beta2 ** step)
    m_hat = m / bc1
    v_hat = v / bc2

    p = p * (1.0 - lr * weight_decay) - lr * m_hat / (torch.sqrt(v_hat) + eps)

    # Re-quantize m (int8 signed [-127, 127]) and v (uint8 unsigned [0, 255])
    new_ms = m.abs().amax(dim=-1).clamp(min=1e-12) / 127.0
    new_mq = torch.round(m / new_ms.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)

    new_vs = v.amax(dim=-1).clamp(min=1e-12) / 255.0
    new_vq = torch.round(v / new_vs.unsqueeze(-1)).clamp(0, 255).to(torch.uint8)

    param.copy_(p.view_as(param).to(param.dtype))
    m_q.copy_(new_mq.view_as(m_q))
    m_scale.copy_(new_ms)
    v_q.copy_(new_vq.view_as(v_q))
    v_scale.copy_(new_vs)
    return param, m_q, m_scale, v_q, v_scale


def get_test_cases() -> list[dict]:
    return [
        {"n_elems": 65536, "dtype": "float32"},
        {"n_elems": 1048576, "dtype": "float16"},
        {"n_elems": 1048576, "dtype": "bfloat16"},
    ]
