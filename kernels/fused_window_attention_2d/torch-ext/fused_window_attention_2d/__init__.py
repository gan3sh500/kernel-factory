"""Fused Triton 2D Window Attention (SAM 2 Hiera / Florence-2 DaViT) - 3 Modes.

Eliminates window_partition / permute / contiguous / window_unpartition HBM copies by
indexing 2D spatial (H_img, W_img) windows directly into SRAM Tensor-Core FlashAttention.
"""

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
            triton.Config({}, num_warps=8, num_stages=2),
        ],
        key=["D", "WIN", "SAVE_LSE"],
    )
    @triton.jit
    def _window_attn_2d_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        lse_ptr,
        n_heads,
        nw,
        stride_b,
        stride_y,
        stride_x,
        stride_h,
        sm_scale,
        D: tl.constexpr,
        WIN: tl.constexpr,
        WIN_SQ: tl.constexpr,
        SAVE_LSE: tl.constexpr,
    ):
        win_idx = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // n_heads
        h = bh % n_heads

        wh = win_idx // nw
        ww = win_idx % nw

        offs_tok = tl.arange(0, WIN_SQ)
        dy = offs_tok // WIN
        dx = offs_tok % WIN
        y = wh * WIN + dy
        x = ww * WIN + dx
        offs_d = tl.arange(0, D)

        ptrs = b * stride_b + y[:, None] * stride_y + x[:, None] * stride_x + h * stride_h + offs_d[None, :]
        q = tl.load(q_ptr + ptrs, eviction_policy="evict_first")
        k = tl.load(k_ptr + ptrs, eviction_policy="evict_first")
        v = tl.load(v_ptr + ptrs, eviction_policy="evict_first")

        s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
        m = tl.max(s, axis=1)
        p = tl.exp(s - m[:, None])
        l = tl.sum(p, axis=1)
        probs = (p / l[:, None]).to(v.dtype)
        o = tl.dot(probs, v).to(tl.float32)

        tl.store(o_ptr + ptrs, o.to(q.dtype))
        if SAVE_LSE:
            lse = m + tl.log(l)
            lse_off = (bh * (tl.num_programs(0)) + win_idx) * WIN_SQ + offs_tok
            tl.store(lse_ptr + lse_off, lse)

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4, num_stages=1),
            triton.Config({}, num_warps=8, num_stages=1),
        ],
        key=["D", "WIN"],
    )
    @triton.jit
    def _window_attn_2d_bwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        do_ptr,
        lse_ptr,
        dq_ptr,
        dk_ptr,
        dv_ptr,
        n_heads,
        nw,
        stride_b,
        stride_y,
        stride_x,
        stride_h,
        sm_scale,
        D: tl.constexpr,
        WIN: tl.constexpr,
        WIN_SQ: tl.constexpr,
    ):
        win_idx = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // n_heads
        h = bh % n_heads

        wh = win_idx // nw
        ww = win_idx % nw

        offs_tok = tl.arange(0, WIN_SQ)
        y = wh * WIN + (offs_tok // WIN)
        x = ww * WIN + (offs_tok % WIN)
        offs_d = tl.arange(0, D)

        ptrs = b * stride_b + y[:, None] * stride_y + x[:, None] * stride_x + h * stride_h + offs_d[None, :]
        q = tl.load(q_ptr + ptrs, eviction_policy="evict_first")
        k = tl.load(k_ptr + ptrs, eviction_policy="evict_first")
        v = tl.load(v_ptr + ptrs, eviction_policy="evict_first")
        o = tl.load(o_ptr + ptrs, eviction_policy="evict_first").to(tl.float32)
        do = tl.load(do_ptr + ptrs, eviction_policy="evict_first")
        lse_off = (bh * (tl.num_programs(0)) + win_idx) * WIN_SQ + offs_tok
        lse = tl.load(lse_ptr + lse_off)

        s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
        p = tl.exp(s - lse[:, None])

        dv = tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)
        dp = tl.dot(do, tl.trans(v)).to(tl.float32)
        delta = tl.sum(o * do.to(tl.float32), axis=1)
        ds = p * (dp - delta[:, None]) * sm_scale

        dq = tl.dot(ds.to(k.dtype), k).to(tl.float32)
        dk = tl.dot(tl.trans(ds.to(q.dtype)), q).to(tl.float32)

        tl.store(dq_ptr + ptrs, dq.to(q.dtype))
        tl.store(dk_ptr + ptrs, dk.to(k.dtype))
        tl.store(dv_ptr + ptrs, dv.to(v.dtype))

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(q, k, v, window_size: int):
    B, H_img, W_img, n_heads, D = q.shape
    nh, nw, ws = H_img // window_size, W_img // window_size, window_size

    def _p(x):
        return x.view(B, nh, ws, nw, ws, n_heads, D).permute(0, 1, 3, 5, 2, 4, 6).contiguous().view(B * nh * nw, n_heads, ws * ws, D)

    qw, kw, vw = _p(q), _p(k), _p(v)
    s = torch.matmul(qw.float(), kw.float().transpose(-2, -1)) / math.sqrt(D)
    ow = torch.matmul(torch.softmax(s, dim=-1), vw.float()).to(q.dtype)
    return ow.view(B, nh, nw, n_heads, ws, ws, D).permute(0, 1, 4, 2, 5, 3, 6).contiguous().view(B, H_img, W_img, n_heads, D)


def _triton_forward(q, k, v, window_size: int, save_lse: bool):
    B, H_img, W_img, n_heads, D = q.shape
    nh, nw = H_img // window_size, W_img // window_size
    num_wins = nh * nw
    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    o = torch.empty_like(q_c)
    lse = torch.empty((B * n_heads * num_wins * window_size * window_size,), device=q.device, dtype=torch.float32) if save_lse else q_c
    sm_scale = 1.0 / math.sqrt(D)

    _window_attn_2d_fwd_kernel[(num_wins, B * n_heads)](
        q_c, k_c, v_c, o, lse,
        n_heads, nw,
        q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
        sm_scale, D=D, WIN=window_size, WIN_SQ=window_size * window_size, SAVE_LSE=save_lse,
    )
    return o, (lse if save_lse else None)


def fused_window_attention_2d_inference(q, k, v, window_size: int = 8):
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, v, window_size)
    o, _ = _triton_forward(q, k, v, window_size, save_lse=False)
    return o


class _FusedWindowAttn2DFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, window_size: int):
        o, lse = _triton_forward(q, k, v, window_size, save_lse=True)
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.window_size = window_size
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        B, H_img, W_img, n_heads, D = q.shape
        ws = ctx.window_size
        nh, nw = H_img // ws, W_img // ws
        q_c, k_c, v_c, o_c, do_c = q.contiguous(), k.contiguous(), v.contiguous(), o.contiguous(), do.contiguous()
        dq, dk, dv = torch.empty_like(q_c), torch.empty_like(k_c), torch.empty_like(v_c)
        sm_scale = 1.0 / math.sqrt(D)

        _window_attn_2d_bwd_kernel[(nh * nw, B * n_heads)](
            q_c, k_c, v_c, o_c, do_c, lse, dq, dk, dv,
            n_heads, nw,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            sm_scale, D=D, WIN=ws, WIN_SQ=ws * ws,
        )
        return dq, dk, dv, None


def fused_window_attention_2d_training(q, k, v, window_size: int = 8):
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, v, window_size)
    return _FusedWindowAttn2DFn.apply(q, k, v, window_size)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_window_attention_2d", mutates_args=())
    def _compile_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window_size: int) -> torch.Tensor:
        return fused_window_attention_2d_inference(q, k, v, window_size)

    @_compile_op.register_fake
    def _compile_op_fake(q, k, v, window_size):
        return torch.empty_like(q)


def fused_window_attention_2d_compile(q, k, v, window_size: int = 8):
    if hasattr(torch.library, "custom_op"):
        return _compile_op(q, k, v, window_size)
    return fused_window_attention_2d_inference(q, k, v, window_size)


fused_window_attention_2d = fused_window_attention_2d_inference
