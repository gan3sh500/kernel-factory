"""Fused O(L*W) Triton Sliding-Window FlashAttention (Gemma-4 / gpt-oss-20b / Mistral) - 3 Modes."""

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
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        ],
        key=["D", "SAVE_LSE"],
    )
    @triton.jit
    def _swa_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        lse_ptr,
        L,
        window_size,
        stride_bh,
        stride_l,
        stride_lse_bh,
        sm_scale,
        D: tl.constexpr,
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

        # True O(L * W): skip all KV blocks before (pid_m * BLOCK_M - window_size)
        first_m = pid_m * BLOCK_M
        start_n_begin = tl.maximum(0, ((first_m - window_size + 1) // BLOCK_N) * BLOCK_N)
        end_n = tl.minimum(L, (pid_m + 1) * BLOCK_M)

        for start_n in range(start_n_begin, end_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < L
            k = tl.load(k_base + offs_n[:, None] * stride_l + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(v_base + offs_n[:, None] * stride_l + offs_d[None, :], mask=mask_n[:, None], other=0.0)

            s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            diff = offs_m[:, None] - offs_n[None, :]
            valid = (diff >= 0) & (diff < window_size) & mask_n[None, :]
            s = tl.where(valid, s, -1.0e9)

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
            tl.store(lse_ptr + bh * stride_lse_bh + offs_m, m_i + tl.log(l_i), mask=mask_m)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=1),
        ],
        key=["D"],
    )
    @triton.jit
    def _swa_bwd_dkdv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        dk_ptr,
        dv_ptr,
        L,
        window_size,
        stride_bh,
        stride_l,
        stride_lse_bh,
        sm_scale,
        D: tl.constexpr,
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

        # Only query blocks m in [pid_n * BLOCK_N, (pid_n + 1) * BLOCK_N + window_size)
        start_m_begin = pid_n * BLOCK_N
        end_m = tl.minimum(L, (pid_n + 1) * BLOCK_N + window_size)

        for start_m in range(start_m_begin, end_m, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < L
            q = tl.load(q_base + offs_m[:, None] * stride_l + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            do = tl.load(do_base + offs_m[:, None] * stride_l + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            lse = tl.load(lse_ptr + bh * stride_lse_bh + offs_m, mask=mask_m, other=0.0)
            delta = tl.load(delta_ptr + bh * stride_lse_bh + offs_m, mask=mask_m, other=0.0)

            s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            diff = offs_m[:, None] - offs_n[None, :]
            valid = (diff >= 0) & (diff < window_size) & mask_m[:, None] & mask_n[None, :]
            p = tl.where(valid, tl.exp(s - lse[:, None]), 0.0)

            dv += tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)
            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds = p * (dp - delta[:, None]) * sm_scale
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q).to(tl.float32)

        tl.store(dk_ptr + bh * stride_bh + offs_n[:, None] * stride_l + offs_d[None, :], dk, mask=mask_n[:, None])
        tl.store(dv_ptr + bh * stride_bh + offs_n[:, None] * stride_l + offs_d[None, :], dv, mask=mask_n[:, None])

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=1),
        ],
        key=["D"],
    )
    @triton.jit
    def _swa_bwd_dq_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        dq_ptr,
        L,
        window_size,
        stride_bh,
        stride_l,
        stride_lse_bh,
        sm_scale,
        D: tl.constexpr,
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

        first_m = pid_m * BLOCK_M
        start_n_begin = tl.maximum(0, ((first_m - window_size + 1) // BLOCK_N) * BLOCK_N)
        end_n = tl.minimum(L, (pid_m + 1) * BLOCK_M)

        for start_n in range(start_n_begin, end_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < L
            k = tl.load(k_base + offs_n[:, None] * stride_l + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(v_base + offs_n[:, None] * stride_l + offs_d[None, :], mask=mask_n[:, None], other=0.0)

            s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            diff = offs_m[:, None] - offs_n[None, :]
            valid = (diff >= 0) & (diff < window_size) & mask_m[:, None] & mask_n[None, :]
            p = tl.where(valid, tl.exp(s - lse[:, None]), 0.0)

            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds = p * (dp - delta[:, None]) * sm_scale
            dq += tl.dot(ds.to(k.dtype), k).to(tl.float32)

        tl.store(dq_ptr + bh * stride_bh + offs_m[:, None] * stride_l + offs_d[None, :], dq, mask=mask_m[:, None])

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(q, k, v, window_size: int):
    dtype = q.dtype
    qf, kf, vf = q.to(torch.float32), k.to(torch.float32), v.to(torch.float32)
    L = qf.shape[-2]
    s = torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(qf.shape[-1])
    row = torch.arange(L, device=q.device)[:, None]
    col = torch.arange(L, device=q.device)[None, :]
    s = s.masked_fill(~((col <= row) & ((row - col) < window_size)), float("-inf"))
    return torch.matmul(torch.softmax(s, dim=-1), vf).to(dtype)


def _triton_forward(q, k, v, window_size: int, save_lse: bool):
    B, H, L, D = q.shape
    BH = B * H
    q_3d = q.contiguous().view(BH, L, D)
    k_3d = k.contiguous().view(BH, L, D)
    v_3d = v.contiguous().view(BH, L, D)
    o_3d = torch.empty_like(q_3d)
    lse = torch.empty((BH, L), device=q.device, dtype=torch.float32) if save_lse else q_3d
    sm_scale = 1.0 / math.sqrt(D)

    _swa_fwd_kernel[lambda meta: (triton.cdiv(L, meta["BLOCK_M"]), BH)](
        q_3d, k_3d, v_3d, o_3d, lse, L, window_size,
        q_3d.stride(0), q_3d.stride(1), lse.stride(0) if save_lse else 0,
        sm_scale, D=D, SAVE_LSE=save_lse,
    )
    return o_3d.view_as(q), (lse if save_lse else None)


def fused_sliding_window_attention_inference(q, k, v, window_size: int = 512):
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, v, window_size)
    o, _ = _triton_forward(q, k, v, window_size, save_lse=False)
    return o


class _FusedSWAFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, window_size: int):
        o, lse = _triton_forward(q, k, v, window_size, save_lse=True)
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.window_size = window_size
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

        _swa_bwd_dkdv_kernel[lambda meta: (triton.cdiv(L, meta["BLOCK_N"]), BH)](
            q_3d, k_3d, v_3d, do_3d, lse, delta, dk_3d, dv_3d,
            L, ctx.window_size, q_3d.stride(0), q_3d.stride(1), lse.stride(0), sm_scale, D=D,
        )
        _swa_bwd_dq_kernel[lambda meta: (triton.cdiv(L, meta["BLOCK_M"]), BH)](
            q_3d, k_3d, v_3d, do_3d, lse, delta, dq_3d,
            L, ctx.window_size, q_3d.stride(0), q_3d.stride(1), lse.stride(0), sm_scale, D=D,
        )
        return dq_3d.view_as(q), dk_3d.view_as(k), dv_3d.view_as(v), None


def fused_sliding_window_attention_training(q, k, v, window_size: int = 512):
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, v, window_size)
    return _FusedSWAFn.apply(q, k, v, window_size)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_sliding_window_attention", mutates_args=())
    def _compile_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window_size: int) -> torch.Tensor:
        return fused_sliding_window_attention_inference(q, k, v, window_size)

    @_compile_op.register_fake
    def _compile_op_fake(q, k, v, window_size):
        return torch.empty_like(q)


def fused_sliding_window_attention_compile(q, k, v, window_size: int = 512):
    if hasattr(torch.library, "custom_op"):
        return _compile_op(q, k, v, window_size)
    return fused_sliding_window_attention_inference(q, k, v, window_size)


fused_sliding_window_attention = fused_sliding_window_attention_inference
