"""Fused Triton Inkling / Inkling-2 Relative Attention + Learned Sinks - 3 Modes."""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        ],
        key=["L", "D"],
    )
    @triton.jit
    def _inkling_rel_attn_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        rb_ptr,
        slope_ptr,
        sink_ptr,
        o_ptr,
        lse_ptr,
        L,
        H,
        scale,
        stride_bh,
        stride_l,
        stride_rb_bh,
        stride_lse_bh,
        D: tl.constexpr,
        SAVE_LSE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        bh = tl.program_id(0)
        m_blk = tl.program_id(1)
        h_idx = bh % H

        offs_m = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < L

        q_base = q_ptr + bh * stride_bh
        k_base = k_ptr + bh * stride_bh
        v_base = v_ptr + bh * stride_bh
        rb_base = rb_ptr + bh * stride_rb_bh

        q = tl.load(q_base + offs_m[:, None] * stride_l + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        in_dtype = q.dtype

        slope = tl.load(slope_ptr + h_idx).to(tl.float32)
        sink = tl.load(sink_ptr + h_idx).to(tl.float32)

        # Initialize online softmax with learned sink logit (exp(sink - sink) = 1.0, value = 0)
        m_i = tl.full((BLOCK_M,), sink, dtype=tl.float32)
        l_i = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

        end_n = tl.minimum((m_blk + 1) * BLOCK_M, L)
        for n_start in range(0, end_n, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < L

            k = tl.load(k_base + offs_n[:, None] * stride_l + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(v_base + offs_n[:, None] * stride_l + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            rb = tl.load(rb_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)

            qk = tl.dot(q, tl.trans(k)) * scale
            dist = (offs_n[None, :] - offs_m[:, None]).to(tl.float32)
            qk = qk + slope * dist + rb[None, :]

            causal = (offs_n[None, :] <= offs_m[:, None]) & mask_n[None, :]
            qk = tl.where(causal, qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(in_dtype), v)
            m_i = m_ij

        out = acc / l_i[:, None]
        o_base = o_ptr + bh * stride_bh
        tl.store(o_base + offs_m[:, None] * stride_l + offs_d[None, :], out, mask=mask_m[:, None])
        if SAVE_LSE:
            lse = m_i + tl.log(l_i)
            tl.store(lse_ptr + bh * stride_lse_bh + offs_m, lse, mask=mask_m)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        ],
        key=["L", "D"],
    )
    @triton.jit
    def _inkling_rel_attn_bwd_dq_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        rb_ptr,
        slope_ptr,
        o_ptr,
        do_ptr,
        lse_ptr,
        dq_ptr,
        L,
        H,
        scale,
        stride_bh,
        stride_l,
        stride_rb_bh,
        stride_lse_bh,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        bh = tl.program_id(0)
        m_blk = tl.program_id(1)
        h_idx = bh % H

        offs_m = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < L

        q_base = q_ptr + bh * stride_bh
        k_base = k_ptr + bh * stride_bh
        v_base = v_ptr + bh * stride_bh
        o_base = o_ptr + bh * stride_bh
        do_base = do_ptr + bh * stride_bh
        rb_base = rb_ptr + bh * stride_rb_bh

        q = tl.load(q_base + offs_m[:, None] * stride_l + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        o = tl.load(o_base + offs_m[:, None] * stride_l + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        do = tl.load(do_base + offs_m[:, None] * stride_l + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        lse = tl.load(lse_ptr + bh * stride_lse_bh + offs_m, mask=mask_m, other=0.0)
        slope = tl.load(slope_ptr + h_idx).to(tl.float32)
        in_dtype = q.dtype

        di = tl.sum(o * do.to(tl.float32), axis=1)
        dq = tl.zeros((BLOCK_M, D), dtype=tl.float32)

        end_n = tl.minimum((m_blk + 1) * BLOCK_M, L)
        for n_start in range(0, end_n, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < L
            k = tl.load(k_base + offs_n[:, None] * stride_l + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(v_base + offs_n[:, None] * stride_l + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            rb = tl.load(rb_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)

            qk = tl.dot(q, tl.trans(k)) * scale + slope * (offs_n[None, :] - offs_m[:, None]).to(tl.float32) + rb[None, :]
            causal = (offs_n[None, :] <= offs_m[:, None]) & mask_n[None, :]
            p = tl.where(causal, tl.exp(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - di[:, None]) * scale
            dq += tl.dot(ds.to(in_dtype), k)

        tl.store(dq_ptr + bh * stride_bh + offs_m[:, None] * stride_l + offs_d[None, :], dq, mask=mask_m[:, None])

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=1),
        ],
        key=["L", "D"],
    )
    @triton.jit
    def _inkling_rel_attn_bwd_dkv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        rb_ptr,
        slope_ptr,
        o_ptr,
        do_ptr,
        lse_ptr,
        dk_ptr,
        dv_ptr,
        drb_ptr,
        L,
        H,
        scale,
        stride_bh,
        stride_l,
        stride_rb_bh,
        stride_lse_bh,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        bh = tl.program_id(0)
        n_blk = tl.program_id(1)
        h_idx = bh % H

        offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D)
        mask_n = offs_n < L

        q_base = q_ptr + bh * stride_bh
        k_base = k_ptr + bh * stride_bh
        v_base = v_ptr + bh * stride_bh
        o_base = o_ptr + bh * stride_bh
        do_base = do_ptr + bh * stride_bh
        rb_base = rb_ptr + bh * stride_rb_bh

        k = tl.load(k_base + offs_n[:, None] * stride_l + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(v_base + offs_n[:, None] * stride_l + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        rb = tl.load(rb_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        slope = tl.load(slope_ptr + h_idx).to(tl.float32)
        in_dtype = k.dtype

        dk = tl.zeros((BLOCK_N, D), dtype=tl.float32)
        dv = tl.zeros((BLOCK_N, D), dtype=tl.float32)
        drb = tl.zeros((BLOCK_N,), dtype=tl.float32)

        start_m = n_blk * BLOCK_N
        for m_start in range(start_m, L, BLOCK_M):
            offs_m = m_start + tl.arange(0, BLOCK_M)
            mask_m = offs_m < L
            q = tl.load(q_base + offs_m[:, None] * stride_l + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            o = tl.load(o_base + offs_m[:, None] * stride_l + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
            do = tl.load(do_base + offs_m[:, None] * stride_l + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            lse = tl.load(lse_ptr + bh * stride_lse_bh + offs_m, mask=mask_m, other=0.0)
            di = tl.sum(o * do.to(tl.float32), axis=1)

            qk = tl.dot(q, tl.trans(k)) * scale + slope * (offs_n[None, :] - offs_m[:, None]).to(tl.float32) + rb[None, :]
            causal = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
            p = tl.where(causal, tl.exp(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds_unscaled = p * (dp - di[:, None])
            drb += tl.sum(ds_unscaled, axis=0)
            dv += tl.dot(tl.trans(p.to(in_dtype)), do)
            dk += tl.dot(tl.trans((ds_unscaled * scale).to(in_dtype)), q)

        tl.store(dk_ptr + bh * stride_bh + offs_n[:, None] * stride_l + offs_d[None, :], dk, mask=mask_n[:, None])
        tl.store(dv_ptr + bh * stride_bh + offs_n[:, None] * stride_l + offs_d[None, :], dv, mask=mask_n[:, None])
        tl.store(drb_ptr + bh * stride_rb_bh + offs_n, drb, mask=mask_n)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(q, k, v, rel_bias, slopes, sink_logits):
    orig_dtype = q.dtype
    B, H, L, D = q.shape
    scale = 1.0 / math.sqrt(D)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    pos = torch.arange(L, device=q.device, dtype=torch.float32)
    scores = scores + slopes.float().view(1, H, 1, 1) * (pos[None, :] - pos[:, None]).view(1, 1, L, L)
    scores = scores + rel_bias.float().view(B, H, 1, L)
    mask = torch.triu(torch.ones((L, L), device=q.device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask.view(1, 1, L, L), float("-inf"))
    sink = sink_logits.float().view(1, H, 1, 1).expand(B, H, L, 1)
    probs = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
    return torch.matmul(probs, v.float()).to(orig_dtype)


def fused_inkling_relative_attention_inference(q, k, v, rel_bias, slopes, sink_logits):
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, v, rel_bias, slopes, sink_logits)
    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    rb_c, sl_c, sk_c = rel_bias.contiguous(), slopes.contiguous(), sink_logits.contiguous()
    B, H, L, D = q_c.shape
    BH = B * H
    o = torch.empty_like(q_c)
    dummy = torch.empty(1, device=q_c.device, dtype=torch.float32)
    _inkling_rel_attn_fwd_kernel[lambda meta: (BH, triton.cdiv(L, meta["BLOCK_M"]))](
        q_c.view(BH, L, D),
        k_c.view(BH, L, D),
        v_c.view(BH, L, D),
        rb_c.view(BH, L),
        sl_c,
        sk_c,
        o.view(BH, L, D),
        dummy,
        L,
        H,
        1.0 / math.sqrt(D),
        L * D,
        D,
        L,
        L,
        D=D,
        SAVE_LSE=False,
    )
    return o


class _FusedInklingRelAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, rel_bias, slopes, sink_logits):
        q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
        rb_c, sl_c, sk_c = rel_bias.contiguous(), slopes.contiguous(), sink_logits.contiguous()
        B, H, L, D = q_c.shape
        BH = B * H
        o = torch.empty_like(q_c)
        lse = torch.empty((BH, L), device=q_c.device, dtype=torch.float32)
        _inkling_rel_attn_fwd_kernel[lambda meta: (BH, triton.cdiv(L, meta["BLOCK_M"]))](
            q_c.view(BH, L, D),
            k_c.view(BH, L, D),
            v_c.view(BH, L, D),
            rb_c.view(BH, L),
            sl_c,
            sk_c,
            o.view(BH, L, D),
            lse,
            L,
            H,
            1.0 / math.sqrt(D),
            L * D,
            D,
            L,
            L,
            D=D,
            SAVE_LSE=True,
        )
        ctx.save_for_backward(q_c, k_c, v_c, rb_c, sl_c, sk_c, o, lse)
        return o

    @staticmethod
    def backward(ctx, do):
        q_c, k_c, v_c, rb_c, sl_c, sk_c, o, lse = ctx.saved_tensors
        do_c = do.contiguous()
        B, H, L, D = q_c.shape
        BH = B * H
        scale = 1.0 / math.sqrt(D)
        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)
        dv = torch.empty_like(v_c)
        drb = torch.empty_like(rb_c)

        _inkling_rel_attn_bwd_dq_kernel[lambda meta: (BH, triton.cdiv(L, meta["BLOCK_M"]))](
            q_c.view(BH, L, D),
            k_c.view(BH, L, D),
            v_c.view(BH, L, D),
            rb_c.view(BH, L),
            sl_c,
            o.view(BH, L, D),
            do_c.view(BH, L, D),
            lse,
            dq.view(BH, L, D),
            L,
            H,
            scale,
            L * D,
            D,
            L,
            L,
            D=D,
        )
        _inkling_rel_attn_bwd_dkv_kernel[lambda meta: (BH, triton.cdiv(L, meta["BLOCK_N"]))](
            q_c.view(BH, L, D),
            k_c.view(BH, L, D),
            v_c.view(BH, L, D),
            rb_c.view(BH, L),
            sl_c,
            o.view(BH, L, D),
            do_c.view(BH, L, D),
            lse,
            dk.view(BH, L, D),
            dv.view(BH, L, D),
            drb.view(BH, L),
            L,
            H,
            scale,
            L * D,
            D,
            L,
            L,
            D=D,
        )
        # Exact gradient wrt sink_logits: -sum_{b, i} p_sink[b, h, i] * D_i
        di = (o.float() * do_c.float()).sum(dim=-1)  # [B, H, L]
        p_sink = torch.exp(sk_c.float().view(1, H, 1) - lse.view(B, H, L))
        dsink = -(p_sink * di).sum(dim=(0, 2)).to(sk_c.dtype)
        return dq, dk, dv, drb, None, dsink


def fused_inkling_relative_attention_training(q, k, v, rel_bias, slopes, sink_logits):
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, v, rel_bias, slopes, sink_logits)
    return _FusedInklingRelAttnFn.apply(q, k, v, rel_bias, slopes, sink_logits)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_inkling_relative_attention", mutates_args=())
    def _compile_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rel_bias: torch.Tensor,
        slopes: torch.Tensor,
        sink_logits: torch.Tensor,
    ) -> torch.Tensor:
        return fused_inkling_relative_attention_inference(q, k, v, rel_bias, slopes, sink_logits)

    @_compile_op.register_fake
    def _compile_op_fake(q, k, v, rel_bias, slopes, sink_logits):
        return torch.empty_like(q)


def fused_inkling_relative_attention_compile(q, k, v, rel_bias, slopes, sink_logits):
    if hasattr(torch.library, "custom_op"):
        return _compile_op(q, k, v, rel_bias, slopes, sink_logits)
    return fused_inkling_relative_attention_inference(q, k, v, rel_bias, slopes, sink_logits)


fused_inkling_relative_attention = fused_inkling_relative_attention_inference
