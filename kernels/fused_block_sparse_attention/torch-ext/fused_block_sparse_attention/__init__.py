"""Fused Triton Block-Sparse FlashAttention (DeepSeek-V3.2 DSA / Qwen4 QSA) - 3 Modes."""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4, num_stages=1),
            triton.Config({}, num_warps=4, num_stages=2),
            triton.Config({}, num_warps=4, num_stages=3),
            triton.Config({}, num_warps=8, num_stages=2),
            triton.Config({}, num_warps=8, num_stages=3),
        ],
        key=["D", "BLOCK_SIZE", "K_BLOCKS", "SAVE_LSE"],
    )
    @triton.jit
    def _block_sparse_attn_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        idx_ptr,
        o_ptr,
        lse_ptr,
        stride_bh,
        stride_l,
        stride_idx_bh,
        stride_idx_qb,
        stride_lse_bh,
        sm_scale,
        D: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        K_BLOCKS: tl.constexpr,
        SAVE_LSE: tl.constexpr,
    ):
        qb = tl.program_id(0)
        bh = tl.program_id(1)

        offs_m = qb * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        offs_d = tl.arange(0, D)

        q_base = q_ptr + bh * stride_bh
        k_base = k_ptr + bh * stride_bh
        v_base = v_ptr + bh * stride_bh
        o_base = o_ptr + bh * stride_bh
        idx_base = idx_ptr + bh * stride_idx_bh + qb * stride_idx_qb

        q = tl.load(q_base + offs_m[:, None] * stride_l + offs_d[None, :])

        m_i = tl.full((BLOCK_SIZE,), -1.0e9, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_SIZE, D), dtype=tl.float32)

        for i in range(K_BLOCKS):
            kv_blk = tl.load(idx_base + i)
            offs_n = kv_blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

            k = tl.load(k_base + offs_n[:, None] * stride_l + offs_d[None, :])
            v = tl.load(v_base + offs_n[:, None] * stride_l + offs_d[None, :])

            s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            m_ij = tl.max(s, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
            m_i = m_new

        o = acc / l_i[:, None]
        tl.store(o_base + offs_m[:, None] * stride_l + offs_d[None, :], o)
        if SAVE_LSE:
            lse = m_i + tl.log(l_i)
            tl.store(lse_ptr + bh * stride_lse_bh + offs_m, lse)

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4, num_stages=1),
            triton.Config({}, num_warps=8, num_stages=1),
            triton.Config({}, num_warps=4, num_stages=2),
        ],
        key=["D", "BLOCK_SIZE", "K_BLOCKS"],
        reset_to_zero=["dk_ptr", "dv_ptr"],
    )
    @triton.jit
    def _block_sparse_attn_bwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        idx_ptr,
        lse_ptr,
        delta_ptr,
        dq_ptr,
        dk_ptr,
        dv_ptr,
        stride_bh,
        stride_l,
        stride_idx_bh,
        stride_idx_qb,
        stride_lse_bh,
        sm_scale,
        D: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        K_BLOCKS: tl.constexpr,
    ):
        qb = tl.program_id(0)
        bh = tl.program_id(1)
        offs_m = qb * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        offs_d = tl.arange(0, D)

        q_base = q_ptr + bh * stride_bh
        k_base = k_ptr + bh * stride_bh
        v_base = v_ptr + bh * stride_bh
        do_base = do_ptr + bh * stride_bh
        idx_base = idx_ptr + bh * stride_idx_bh + qb * stride_idx_qb

        q = tl.load(q_base + offs_m[:, None] * stride_l + offs_d[None, :])
        do = tl.load(do_base + offs_m[:, None] * stride_l + offs_d[None, :])
        lse = tl.load(lse_ptr + bh * stride_lse_bh + offs_m)
        delta = tl.load(delta_ptr + bh * stride_lse_bh + offs_m)

        dq = tl.zeros((BLOCK_SIZE, D), dtype=tl.float32)

        for i in range(K_BLOCKS):
            kv_blk = tl.load(idx_base + i)
            offs_n = kv_blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            k = tl.load(k_base + offs_n[:, None] * stride_l + offs_d[None, :])
            v = tl.load(v_base + offs_n[:, None] * stride_l + offs_d[None, :])

            s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            p = tl.exp(s - lse[:, None])

            dv_blk = tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)
            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds = p * (dp - delta[:, None]) * sm_scale
            dk_blk = tl.dot(tl.trans(ds.to(q.dtype)), q).to(tl.float32)
            dq += tl.dot(ds.to(k.dtype), k).to(tl.float32)

            tl.atomic_add(dk_ptr + bh * stride_bh + offs_n[:, None] * stride_l + offs_d[None, :], dk_blk)
            tl.atomic_add(dv_ptr + bh * stride_bh + offs_n[:, None] * stride_l + offs_d[None, :], dv_blk)

        tl.store(dq_ptr + bh * stride_bh + offs_m[:, None] * stride_l + offs_d[None, :], dq)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(q, k, v, block_indices, block_size: int):
    dtype = q.dtype
    qf, kf, vf = q.to(torch.float32), k.to(torch.float32), v.to(torch.float32)
    B, H, L, D = qf.shape
    num_blocks = L // block_size
    mask = torch.zeros((B, H, num_blocks, num_blocks), device=q.device, dtype=torch.bool)
    mask.scatter_(-1, block_indices.to(torch.int64), True)
    tok_mask = mask[:, :, :, None, :, None].expand(B, H, num_blocks, block_size, num_blocks, block_size).reshape(B, H, L, L)
    s = torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(D)
    s = s.masked_fill(~tok_mask, float("-inf"))
    return torch.matmul(torch.softmax(s, dim=-1), vf).to(dtype)


def _triton_forward(q, k, v, block_indices, block_size: int, save_lse: bool):
    B, H, L, D = q.shape
    BH = B * H
    num_qb = L // block_size
    k_blocks = block_indices.shape[-1]

    q_3d = q.contiguous().view(BH, L, D)
    k_3d = k.contiguous().view(BH, L, D)
    v_3d = v.contiguous().view(BH, L, D)
    idx_3d = block_indices.contiguous().view(BH, num_qb, k_blocks)
    o_3d = torch.empty_like(q_3d)
    lse = torch.empty((BH, L), device=q.device, dtype=torch.float32) if save_lse else q_3d
    sm_scale = 1.0 / math.sqrt(D)

    _block_sparse_attn_fwd_kernel[(num_qb, BH)](
        q_3d,
        k_3d,
        v_3d,
        idx_3d,
        o_3d,
        lse,
        q_3d.stride(0),
        q_3d.stride(1),
        idx_3d.stride(0),
        idx_3d.stride(1),
        lse.stride(0) if save_lse else 0,
        sm_scale,
        D=D,
        BLOCK_SIZE=block_size,
        K_BLOCKS=k_blocks,
        SAVE_LSE=save_lse,
    )
    return o_3d.view_as(q), (lse if save_lse else None)


# 1. INFERENCE MODE
def fused_block_sparse_attention_inference(q, k, v, block_indices, block_size: int = 64):
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, v, block_indices, block_size)
    o, _ = _triton_forward(q, k, v, block_indices, block_size, save_lse=False)
    return o


# 2. TRAINING MODE
class _FusedBlockSparseAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, block_indices, block_size: int):
        o, lse = _triton_forward(q, k, v, block_indices, block_size, save_lse=True)
        ctx.save_for_backward(q, k, v, o, block_indices, lse)
        ctx.block_size = block_size
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, block_indices, lse = ctx.saved_tensors
        B, H, L, D = q.shape
        BH = B * H
        bs = ctx.block_size
        num_qb = L // bs
        k_blocks = block_indices.shape[-1]

        q_3d = q.contiguous().view(BH, L, D)
        k_3d = k.contiguous().view(BH, L, D)
        v_3d = v.contiguous().view(BH, L, D)
        o_3d = o.contiguous().view(BH, L, D)
        do_3d = do.contiguous().view(BH, L, D)
        idx_3d = block_indices.contiguous().view(BH, num_qb, k_blocks)

        delta = (o_3d.to(torch.float32) * do_3d.to(torch.float32)).sum(dim=-1).contiguous()
        dq_3d = torch.empty_like(q_3d)
        dk_fp32 = torch.zeros((BH, L, D), device=q.device, dtype=torch.float32)
        dv_fp32 = torch.zeros((BH, L, D), device=q.device, dtype=torch.float32)
        sm_scale = 1.0 / math.sqrt(D)

        _block_sparse_attn_bwd_kernel[(num_qb, BH)](
            q_3d,
            k_3d,
            v_3d,
            do_3d,
            idx_3d,
            lse,
            delta,
            dq_3d,
            dk_fp32,
            dv_fp32,
            q_3d.stride(0),
            q_3d.stride(1),
            idx_3d.stride(0),
            idx_3d.stride(1),
            lse.stride(0),
            sm_scale,
            D=D,
            BLOCK_SIZE=bs,
            K_BLOCKS=k_blocks,
        )
        return dq_3d.view_as(q), dk_fp32.to(k.dtype).view_as(k), dv_fp32.to(v.dtype).view_as(v), None, None


def fused_block_sparse_attention_training(q, k, v, block_indices, block_size: int = 64):
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, v, block_indices, block_size)
    return _FusedBlockSparseAttentionFn.apply(q, k, v, block_indices, block_size)


# 3. COMPILE MODE
if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_block_sparse_attention", mutates_args=())
    def _compile_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_indices: torch.Tensor, block_size: int) -> torch.Tensor:
        return fused_block_sparse_attention_inference(q, k, v, block_indices, block_size)

    @_compile_op.register_fake
    def _compile_op_fake(q, k, v, block_indices, block_size):
        return torch.empty_like(q)


def fused_block_sparse_attention_compile(q, k, v, block_indices, block_size: int = 64):
    if hasattr(torch.library, "custom_op"):
        return _compile_op(q, k, v, block_indices, block_size)
    return fused_block_sparse_attention_inference(q, k, v, block_indices, block_size)


fused_block_sparse_attention = fused_block_sparse_attention_inference
