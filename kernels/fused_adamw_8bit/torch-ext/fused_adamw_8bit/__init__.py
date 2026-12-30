"""Fused Triton Block-Wise 8-Bit AdamW Optimizer (4x Less Optimizer VRAM, Zero bitsandbytes) - 3 Modes."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCKS_PER_PROG": 2}, num_warps=4, num_stages=1),
            triton.Config({"BLOCKS_PER_PROG": 4}, num_warps=4, num_stages=2),
            triton.Config({"BLOCKS_PER_PROG": 8}, num_warps=8, num_stages=2),
        ],
        key=["BLOCK_SIZE"],
        restore_value=["p_ptr", "mq_ptr", "ms_ptr", "vq_ptr", "vs_ptr"],
    )
    @triton.jit
    def _adamw_8bit_kernel(
        p_ptr,
        g_ptr,
        mq_ptr,
        ms_ptr,
        vq_ptr,
        vs_ptr,
        n_blocks,
        lr,
        beta1,
        beta2,
        inv_bc1,
        inv_bc2,
        eps,
        wd_mult,
        BLOCK_SIZE: tl.constexpr,
        BLOCKS_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b_start = pid * BLOCKS_PER_PROG
        offs_b = b_start + tl.arange(0, BLOCKS_PER_PROG)
        offs_k = tl.arange(0, BLOCK_SIZE)
        mask_b = offs_b < n_blocks

        ptrs = offs_b[:, None] * BLOCK_SIZE + offs_k[None, :]
        p = tl.load(p_ptr + ptrs, mask=mask_b[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        g = tl.load(g_ptr + ptrs, mask=mask_b[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)

        mq = tl.load(mq_ptr + ptrs, mask=mask_b[:, None], other=0, eviction_policy="evict_first").to(tl.float32)
        ms = tl.load(ms_ptr + offs_b, mask=mask_b, other=0.0).to(tl.float32)
        vq = tl.load(vq_ptr + ptrs, mask=mask_b[:, None], other=0, eviction_policy="evict_first").to(tl.float32)
        vs = tl.load(vs_ptr + offs_b, mask=mask_b, other=0.0).to(tl.float32)

        m = beta1 * (mq * ms[:, None]) + (1.0 - beta1) * g
        v = beta2 * (vq * vs[:, None]) + (1.0 - beta2) * (g * g)

        m_hat = m * inv_bc1
        v_hat = v * inv_bc2
        p_new = p * wd_mult - lr * m_hat / (tl.sqrt(v_hat) + eps)

        new_ms = tl.maximum(tl.max(tl.abs(m), axis=1), 1e-12) / 127.0
        new_mq = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(m / new_ms[:, None]), -127.0), 127.0).to(tl.int8)

        new_vs = tl.maximum(tl.max(v, axis=1), 1e-12) / 255.0
        new_vq = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(v / new_vs[:, None]), 0.0), 255.0).to(tl.uint8)

        tl.store(p_ptr + ptrs, p_new, mask=mask_b[:, None])
        tl.store(mq_ptr + ptrs, new_mq, mask=mask_b[:, None])
        tl.store(ms_ptr + offs_b, new_ms, mask=mask_b)
        tl.store(vq_ptr + ptrs, new_vq, mask=mask_b[:, None])
        tl.store(vs_ptr + offs_b, new_vs, mask=mask_b)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(param, grad, m_q, m_scale, v_q, v_scale, step, lr, beta1, beta2, eps, weight_decay, block_size):
    n = param.numel()
    nb = n // block_size
    p = param.float().view(nb, block_size)
    g = grad.float().view(nb, block_size)
    m = beta1 * (m_q.float().view(nb, block_size) * m_scale.float().unsqueeze(-1)) + (1.0 - beta1) * g
    v = beta2 * (v_q.float().view(nb, block_size) * v_scale.float().unsqueeze(-1)) + (1.0 - beta2) * (g * g)
    p = p * (1.0 - lr * weight_decay) - lr * (m / (1.0 - beta1 ** step)) / (torch.sqrt(v / (1.0 - beta2 ** step)) + eps)
    new_ms = m.abs().amax(dim=-1).clamp(min=1e-12) / 127.0
    new_vs = v.amax(dim=-1).clamp(min=1e-12) / 255.0
    param.copy_(p.view_as(param).to(param.dtype))
    m_q.copy_(torch.round(m / new_ms.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).view_as(m_q))
    m_scale.copy_(new_ms)
    v_q.copy_(torch.round(v / new_vs.unsqueeze(-1)).clamp(0, 255).to(torch.uint8).view_as(v_q))
    v_scale.copy_(new_vs)
    return param, m_q, m_scale, v_q, v_scale


def fused_adamw_8bit_inference(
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
    if not HAS_TRITON or not param.is_cuda:
        return _pytorch_fallback(param, grad, m_q, m_scale, v_q, v_scale, step, lr, beta1, beta2, eps, weight_decay, block_size)
    n = param.numel()
    n_blocks = n // block_size
    inv_bc1 = 1.0 / (1.0 - (beta1 ** step))
    inv_bc2 = 1.0 / (1.0 - (beta2 ** step))
    wd_mult = 1.0 - lr * weight_decay
    _adamw_8bit_kernel[lambda meta: (triton.cdiv(n_blocks, meta["BLOCKS_PER_PROG"]),)](
        param.view(-1),
        grad.contiguous().view(-1),
        m_q.view(-1),
        m_scale.view(-1),
        v_q.view(-1),
        v_scale.view(-1),
        n_blocks,
        lr,
        beta1,
        beta2,
        inv_bc1,
        inv_bc2,
        eps,
        wd_mult,
        BLOCK_SIZE=block_size,
    )
    return param, m_q, m_scale, v_q, v_scale


def fused_adamw_8bit_training(param, grad, m_q, m_scale, v_q, v_scale, step=1, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, block_size=256):
    return fused_adamw_8bit_inference(param, grad, m_q, m_scale, v_q, v_scale, step, lr, beta1, beta2, eps, weight_decay, block_size)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op(
        "kernel_factory::fused_adamw_8bit",
        mutates_args=("param", "m_q", "m_scale", "v_q", "v_scale"),
    )
    def _compile_op(
        param: torch.Tensor,
        grad: torch.Tensor,
        m_q: torch.Tensor,
        m_scale: torch.Tensor,
        v_q: torch.Tensor,
        v_scale: torch.Tensor,
        step: int,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        weight_decay: float,
        block_size: int,
    ) -> None:
        fused_adamw_8bit_inference(param, grad, m_q, m_scale, v_q, v_scale, step, lr, beta1, beta2, eps, weight_decay, block_size)

    @_compile_op.register_fake
    def _compile_op_fake(param, grad, m_q, m_scale, v_q, v_scale, step, lr, beta1, beta2, eps, weight_decay, block_size):
        return None


def fused_adamw_8bit_compile(param, grad, m_q, m_scale, v_q, v_scale, step=1, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, block_size=256):
    if hasattr(torch.library, "custom_op"):
        _compile_op(param, grad, m_q, m_scale, v_q, v_scale, step, lr, beta1, beta2, eps, weight_decay, block_size)
        return param, m_q, m_scale, v_q, v_scale
    return fused_adamw_8bit_inference(param, grad, m_q, m_scale, v_q, v_scale, step, lr, beta1, beta2, eps, weight_decay, block_size)


fused_adamw_8bit = fused_adamw_8bit_inference
