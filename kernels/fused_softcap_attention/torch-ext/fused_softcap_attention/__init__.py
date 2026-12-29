"""Fused Triton FlashAttention with Logit Soft-Capping (Inference, Training, Compile)."""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        ],
        key=["D", "CAUSAL", "SAVE_LSE"],
    )
    @triton.jit
    def _softcap_attn_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        lse_ptr,
        L,
        stride_bh,
        stride_l,
        stride_lse_bh,
        sm_scale,
        softcap,
        D: tl.constexpr,
        CAUSAL: tl.constexpr,
        SAVE_LSE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        bh = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < L

        q_base = q_ptr + bh * stride_bh
        k_base = k_ptr + bh * stride_bh
        v_base = v_ptr + bh * stride_bh
        o_base = o_ptr + bh * stride_bh

        q = tl.load(q_base + offs_m[:, None] * stride_l + offs_d[None, :], mask=mask_m[:, None], other=0.0)

        m_i = tl.full((BLOCK_M,), -1.0e9, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

        end_n = tl.minimum(L, (pid_m + 1) * BLOCK_M) if CAUSAL else L
        inv_cap = 1.0 / softcap

        for start_n in range(0, end_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < L

            k = tl.load(k_base + offs_n[:, None] * stride_l + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(v_base + offs_n[:, None] * stride_l + offs_d[None, :], mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            # Portable, overflow-free tanh(x) = 2 * sigmoid(2x) - 1
            t = 2.0 * tl.sigmoid(2.0 * (qk * inv_cap)) - 1.0
            s = softcap * t

            if CAUSAL:
                s = tl.where((offs_m[:, None] >= offs_n[None, :]) & mask_n[None, :], s, -1.0e9)
            else:
                s = tl.where(mask_n[None, :], s, -1.0e9)

            m_ij = tl.max(s, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
            m_i = m_new

        o = acc / l_i[:, None]
        tl.store(o_base + offs_m[:, None] * stride_l + offs_d[None, :], o, mask=mask_m[:, None])
        if SAVE_LSE:
            lse = m_i + tl.log(l_i)
            tl.store(lse_ptr + bh * stride_lse_bh + offs_m, lse, mask=mask_m)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=1),
        ],
        key=["D", "CAUSAL"],
    )
    @triton.jit
    def _softcap_attn_bwd_dkdv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        dk_ptr,
        dv_ptr,
        L,
        stride_bh,
        stride_l,
        stride_lse_bh,
        sm_scale,
        softcap,
        D: tl.constexpr,
        CAUSAL: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        bh = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D)
        mask_n = offs_n < L

        q_base = q_ptr + bh * stride_bh
        k_base = k_ptr + bh * stride_bh
        v_base = v_ptr + bh * stride_bh
        do_base = do_ptr + bh * stride_bh

        k = tl.load(k_base + offs_n[:, None] * stride_l + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(v_base + offs_n[:, None] * stride_l + offs_d[None, :], mask=mask_n[:, None], other=0.0)

        dk = tl.zeros((BLOCK_N, D), dtype=tl.float32)
        dv = tl.zeros((BLOCK_N, D), dtype=tl.float32)
        inv_cap = 1.0 / softcap
        start_m_begin = pid_n * BLOCK_N if CAUSAL else 0

        for start_m in range(start_m_begin, L, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < L

            q = tl.load(q_base + offs_m[:, None] * stride_l + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            do = tl.load(do_base + offs_m[:, None] * stride_l + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            lse = tl.load(lse_ptr + bh * stride_lse_bh + offs_m, mask=mask_m, other=0.0)
            delta = tl.load(delta_ptr + bh * stride_lse_bh + offs_m, mask=mask_m, other=0.0)

            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            t = 2.0 * tl.sigmoid(2.0 * (qk * inv_cap)) - 1.0
            s = softcap * t
            valid = (offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :] if CAUSAL else (mask_m[:, None] & mask_n[None, :])
            p = tl.where(valid, tl.exp(s - lse[:, None]), 0.0)

            dv += tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)
            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds = p * (dp - delta[:, None])
            dqk = ds * (1.0 - t * t) * sm_scale
            dk += tl.dot(tl.trans(dqk.to(q.dtype)), q).to(tl.float32)

        tl.store(dk_ptr + bh * stride_bh + offs_n[:, None] * stride_l + offs_d[None, :], dk, mask=mask_n[:, None])
        tl.store(dv_ptr + bh * stride_bh + offs_n[:, None] * stride_l + offs_d[None, :], dv, mask=mask_n[:, None])

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=1),
        ],
        key=["D", "CAUSAL"],
    )
    @triton.jit
    def _softcap_attn_bwd_dq_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        dq_ptr,
        L,
        stride_bh,
        stride_l,
        stride_lse_bh,
        sm_scale,
        softcap,
        D: tl.constexpr,
        CAUSAL: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        bh = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < L

        q_base = q_ptr + bh * stride_bh
        k_base = k_ptr + bh * stride_bh
        v_base = v_ptr + bh * stride_bh
        do_base = do_ptr + bh * stride_bh

        q = tl.load(q_base + offs_m[:, None] * stride_l + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        do = tl.load(do_base + offs_m[:, None] * stride_l + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        lse = tl.load(lse_ptr + bh * stride_lse_bh + offs_m, mask=mask_m, other=0.0)
        delta = tl.load(delta_ptr + bh * stride_lse_bh + offs_m, mask=mask_m, other=0.0)

        dq = tl.zeros((BLOCK_M, D), dtype=tl.float32)
        inv_cap = 1.0 / softcap
        end_n = tl.minimum(L, (pid_m + 1) * BLOCK_M) if CAUSAL else L

        for start_n in range(0, end_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < L
            k = tl.load(k_base + offs_n[:, None] * stride_l + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(v_base + offs_n[:, None] * stride_l + offs_d[None, :], mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            t = 2.0 * tl.sigmoid(2.0 * (qk * inv_cap)) - 1.0
            s = softcap * t
            valid = (offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :] if CAUSAL else (mask_m[:, None] & mask_n[None, :])
            p = tl.where(valid, tl.exp(s - lse[:, None]), 0.0)

            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds = p * (dp - delta[:, None])
            dqk = ds * (1.0 - t * t) * sm_scale
            dq += tl.dot(dqk.to(k.dtype), k).to(tl.float32)

        tl.store(dq_ptr + bh * stride_bh + offs_m[:, None] * stride_l + offs_d[None, :], dq, mask=mask_m[:, None])

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(q, k, v, softcap: float, causal: bool):
    dtype = q.dtype
    qf, kf, vf = q.to(torch.float32), k.to(torch.float32), v.to(torch.float32)
    L = qf.shape[-2]
    s = torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(qf.shape[-1])
    if softcap > 0.0:
        s = softcap * torch.tanh(s / softcap)
    if causal:
        mask = torch.triu(torch.ones((L, L), device=q.device, dtype=torch.bool), diagonal=1)
        s = s.masked_fill(mask, float("-inf"))
    return torch.matmul(torch.softmax(s, dim=-1), vf).to(dtype)


def _triton_forward(q, k, v, softcap: float, causal: bool, save_lse: bool):
    B, H, L, D = q.shape
    BH = B * H
    q_3d = q.contiguous().view(BH, L, D)
    k_3d = k.contiguous().view(BH, L, D)
    v_3d = v.contiguous().view(BH, L, D)
    o_3d = torch.empty_like(q_3d)
    lse = torch.empty((BH, L), device=q.device, dtype=torch.float32) if save_lse else q_3d
    sm_scale = 1.0 / math.sqrt(D)

    grid = lambda meta: (triton.cdiv(L, meta["BLOCK_M"]), BH)
    _softcap_attn_fwd_kernel[grid](
        q_3d,
        k_3d,
        v_3d,
        o_3d,
        lse,
        L,
        q_3d.stride(0),
        q_3d.stride(1),
        lse.stride(0) if save_lse else 0,
        sm_scale,
        softcap,
        D=D,
        CAUSAL=causal,
        SAVE_LSE=save_lse,
    )
    return o_3d.view_as(q), (lse if save_lse else None)


# 1. INFERENCE MODE
def fused_softcap_attention_inference(q, k, v, softcap: float = 50.0, causal: bool = True):
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, v, softcap, causal)
    o, _ = _triton_forward(q, k, v, softcap, causal, save_lse=False)
    return o


# 2. TRAINING MODE
class _FusedSoftcapAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, softcap: float, causal: bool):
        o, lse = _triton_forward(q, k, v, softcap, causal, save_lse=True)
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.softcap = softcap
        ctx.causal = causal
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        B, H, L, D = q.shape
        BH = B * H
        q_3d = q.contiguous().view(BH, L, D)
        k_3d = k.contiguous().view(BH, L, D)
        v_3d = v.contiguous().view(BH, L, D)
        o_3d = o.contiguous().view(BH, L, D)
        do_3d = do.contiguous().view(BH, L, D)

        delta = (o_3d.to(torch.float32) * do_3d.to(torch.float32)).sum(dim=-1).contiguous()
        dq_3d = torch.empty_like(q_3d)
        dk_3d = torch.empty_like(k_3d)
        dv_3d = torch.empty_like(v_3d)
        sm_scale = 1.0 / math.sqrt(D)
        _softcap_attn_bwd_dkdv_kernel[lambda meta: (triton.cdiv(L, meta["BLOCK_N"]), BH)](
            q_3d, k_3d, v_3d, do_3d, lse, delta, dk_3d, dv_3d,
            L, q_3d.stride(0), q_3d.stride(1), lse.stride(0),
            sm_scale, ctx.softcap, D=D, CAUSAL=ctx.causal,
        )
        _softcap_attn_bwd_dq_kernel[lambda meta: (triton.cdiv(L, meta["BLOCK_M"]), BH)](
            q_3d, k_3d, v_3d, do_3d, lse, delta, dq_3d,
            L, q_3d.stride(0), q_3d.stride(1), lse.stride(0),
            sm_scale, ctx.softcap, D=D, CAUSAL=ctx.causal,
        )
        return dq_3d.view_as(q), dk_3d.view_as(k), dv_3d.view_as(v), None, None


def fused_softcap_attention_training(q, k, v, softcap: float = 50.0, causal: bool = True):
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, v, softcap, causal)
    return _FusedSoftcapAttentionFn.apply(q, k, v, softcap, causal)


# 3. COMPILE MODE
if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_softcap_attention", mutates_args=())
    def _compile_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, softcap: float, causal: bool) -> torch.Tensor:
        return fused_softcap_attention_inference(q, k, v, softcap, causal)

    @_compile_op.register_fake
    def _compile_op_fake(q, k, v, softcap, causal):
        return torch.empty_like(q)


def fused_softcap_attention_compile(q, k, v, softcap: float = 50.0, causal: bool = True):
    if hasattr(torch.library, "custom_op"):
        return _compile_op(q, k, v, softcap, causal)
    return fused_softcap_attention_inference(q, k, v, softcap, causal)


fused_softcap_attention = fused_softcap_attention_inference
