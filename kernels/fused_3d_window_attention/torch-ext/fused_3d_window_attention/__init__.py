"""Fused Triton 3D Spatio-Temporal Window Attention (Wan2.1/2.2 / LTX-2.5 / HunyuanVideo) - 3 Modes."""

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
        key=["W_VOL", "D"],
    )
    @triton.jit
    def _window_attn_3d_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        lse_ptr,
        nT,
        nH,
        nW,
        scale,
        stride_bh,
        stride_t,
        stride_h,
        stride_w,
        stride_lse_win,
        WIN_T: tl.constexpr,
        WIN_H: tl.constexpr,
        WIN_W: tl.constexpr,
        W_VOL: tl.constexpr,
        D: tl.constexpr,
        SAVE_LSE: tl.constexpr,
    ):
        bh = tl.program_id(0)
        win_idx = tl.program_id(1)

        tw = win_idx // (nH * nW)
        rem = win_idx % (nH * nW)
        hw = rem // nW
        ww = rem % nW

        offs_vol = tl.arange(0, W_VOL)
        lt = offs_vol // (WIN_H * WIN_W)
        lrem = offs_vol % (WIN_H * WIN_W)
        lh = lrem // WIN_W
        lw = lrem % WIN_W

        base_t = tw * WIN_T + lt
        base_h = hw * WIN_H + lh
        base_w = ww * WIN_W + lw
        offs_d = tl.arange(0, D)

        tok_offs = bh * stride_bh + base_t * stride_t + base_h * stride_h + base_w * stride_w
        ptrs = tok_offs[:, None] + offs_d[None, :]

        q = tl.load(q_ptr + ptrs, eviction_policy="evict_first")
        k = tl.load(k_ptr + ptrs, eviction_policy="evict_first")
        v = tl.load(v_ptr + ptrs, eviction_policy="evict_first")
        in_dtype = q.dtype

        qk = tl.dot(q, tl.trans(k)) * scale
        m = tl.max(qk, axis=1)
        p = tl.exp(qk - m[:, None])
        l = tl.sum(p, axis=1)
        probs = (p / l[:, None]).to(in_dtype)
        out = tl.dot(probs, v)

        tl.store(o_ptr + ptrs, out)
        if SAVE_LSE:
            lse = m + tl.log(l)
            tl.store(lse_ptr + (bh * (nT * nH * nW) + win_idx) * stride_lse_win + offs_vol, lse)

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4, num_stages=1),
            triton.Config({}, num_warps=8, num_stages=1),
        ],
        key=["W_VOL", "D"],
    )
    @triton.jit
    def _window_attn_3d_bwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        do_ptr,
        lse_ptr,
        dq_ptr,
        dk_ptr,
        dv_ptr,
        nT,
        nH,
        nW,
        scale,
        stride_bh,
        stride_t,
        stride_h,
        stride_w,
        stride_lse_win,
        WIN_T: tl.constexpr,
        WIN_H: tl.constexpr,
        WIN_W: tl.constexpr,
        W_VOL: tl.constexpr,
        D: tl.constexpr,
    ):
        bh = tl.program_id(0)
        win_idx = tl.program_id(1)

        tw = win_idx // (nH * nW)
        rem = win_idx % (nH * nW)
        hw = rem // nW
        ww = rem % nW

        offs_vol = tl.arange(0, W_VOL)
        lt = offs_vol // (WIN_H * WIN_W)
        lrem = offs_vol % (WIN_H * WIN_W)
        lh = lrem // WIN_W
        lw = lrem % WIN_W

        base_t = tw * WIN_T + lt
        base_h = hw * WIN_H + lh
        base_w = ww * WIN_W + lw
        offs_d = tl.arange(0, D)

        tok_offs = bh * stride_bh + base_t * stride_t + base_h * stride_h + base_w * stride_w
        ptrs = tok_offs[:, None] + offs_d[None, :]

        q = tl.load(q_ptr + ptrs, eviction_policy="evict_first")
        k = tl.load(k_ptr + ptrs, eviction_policy="evict_first")
        v = tl.load(v_ptr + ptrs, eviction_policy="evict_first")
        o = tl.load(o_ptr + ptrs, eviction_policy="evict_first").to(tl.float32)
        do = tl.load(do_ptr + ptrs, eviction_policy="evict_first")
        lse = tl.load(lse_ptr + (bh * (nT * nH * nW) + win_idx) * stride_lse_win + offs_vol)
        in_dtype = q.dtype

        qk = tl.dot(q, tl.trans(k)) * scale
        p = tl.exp(qk - lse[:, None])
        di = tl.sum(o * do.to(tl.float32), axis=1)
        dp = tl.dot(do, tl.trans(v))
        ds = (p * (dp - di[:, None]) * scale).to(in_dtype)

        dv = tl.dot(tl.trans(p.to(in_dtype)), do)
        dq = tl.dot(ds, k)
        dk = tl.dot(tl.trans(ds), q)

        tl.store(dq_ptr + ptrs, dq)
        tl.store(dk_ptr + ptrs, dk)
        tl.store(dv_ptr + ptrs, dv)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(q, k, v, win_t: int = 4, win_h: int = 4, win_w: int = 4):
    orig_dtype = q.dtype
    B, H, T, Hp, Wp, D = q.shape
    nT, nH, nW = T // win_t, Hp // win_h, Wp // win_w
    vol = win_t * win_h * win_w

    def part(x):
        return (
            x.view(B, H, nT, win_t, nH, win_h, nW, win_w, D)
            .permute(0, 1, 2, 4, 6, 3, 5, 7, 8)
            .contiguous()
            .view(B * H * nT * nH * nW, vol, D)
        )

    qw, kw, vw = part(q).float(), part(k).float(), part(v).float()
    probs = torch.softmax(torch.matmul(qw, kw.transpose(-2, -1)) * (1.0 / math.sqrt(D)), dim=-1)
    out = torch.matmul(probs, vw)
    return (
        out.view(B, H, nT, nH, nW, win_t, win_h, win_w, D)
        .permute(0, 1, 2, 5, 3, 6, 4, 7, 8)
        .contiguous()
        .view(B, H, T, Hp, Wp, D)
        .to(orig_dtype)
    )


def fused_3d_window_attention_inference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    win_t: int = 4,
    win_h: int = 4,
    win_w: int = 4,
) -> torch.Tensor:
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, v, win_t, win_h, win_w)
    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    B, H, T, Hp, Wp, D = q_c.shape
    BH = B * H
    nT, nH, nW = T // win_t, Hp // win_h, Wp // win_w
    vol = win_t * win_h * win_w
    o = torch.empty_like(q_c)
    dummy = torch.empty(1, device=q_c.device, dtype=torch.float32)
    q5 = q_c.view(BH, T, Hp, Wp, D)
    _window_attn_3d_fwd_kernel[(BH, nT * nH * nW)](
        q5,
        k_c.view(BH, T, Hp, Wp, D),
        v_c.view(BH, T, Hp, Wp, D),
        o.view(BH, T, Hp, Wp, D),
        dummy,
        nT,
        nH,
        nW,
        1.0 / math.sqrt(D),
        q5.stride(0),
        q5.stride(1),
        q5.stride(2),
        q5.stride(3),
        vol,
        WIN_T=win_t,
        WIN_H=win_h,
        WIN_W=win_w,
        W_VOL=vol,
        D=D,
        SAVE_LSE=False,
    )
    return o


class _Fused3DWindowAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, win_t: int, win_h: int, win_w: int):
        q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
        B, H, T, Hp, Wp, D = q_c.shape
        BH = B * H
        nT, nH, nW = T // win_t, Hp // win_h, Wp // win_w
        vol = win_t * win_h * win_w
        o = torch.empty_like(q_c)
        lse = torch.empty((BH * nT * nH * nW, vol), device=q_c.device, dtype=torch.float32)
        q5 = q_c.view(BH, T, Hp, Wp, D)
        _window_attn_3d_fwd_kernel[(BH, nT * nH * nW)](
            q5,
            k_c.view(BH, T, Hp, Wp, D),
            v_c.view(BH, T, Hp, Wp, D),
            o.view(BH, T, Hp, Wp, D),
            lse,
            nT,
            nH,
            nW,
            1.0 / math.sqrt(D),
            q5.stride(0),
            q5.stride(1),
            q5.stride(2),
            q5.stride(3),
            vol,
            WIN_T=win_t,
            WIN_H=win_h,
            WIN_W=win_w,
            W_VOL=vol,
            D=D,
            SAVE_LSE=True,
        )
        ctx.save_for_backward(q_c, k_c, v_c, o, lse)
        ctx.win = (win_t, win_h, win_w)
        return o

    @staticmethod
    def backward(ctx, do):
        q_c, k_c, v_c, o, lse = ctx.saved_tensors
        win_t, win_h, win_w = ctx.win
        do_c = do.contiguous()
        B, H, T, Hp, Wp, D = q_c.shape
        BH = B * H
        nT, nH, nW = T // win_t, Hp // win_h, Wp // win_w
        vol = win_t * win_h * win_w
        dq, dk, dv = torch.empty_like(q_c), torch.empty_like(k_c), torch.empty_like(v_c)
        q5 = q_c.view(BH, T, Hp, Wp, D)
        _window_attn_3d_bwd_kernel[(BH, nT * nH * nW)](
            q5,
            k_c.view(BH, T, Hp, Wp, D),
            v_c.view(BH, T, Hp, Wp, D),
            o.view(BH, T, Hp, Wp, D),
            do_c.view(BH, T, Hp, Wp, D),
            lse,
            dq.view(BH, T, Hp, Wp, D),
            dk.view(BH, T, Hp, Wp, D),
            dv.view(BH, T, Hp, Wp, D),
            nT,
            nH,
            nW,
            1.0 / math.sqrt(D),
            q5.stride(0),
            q5.stride(1),
            q5.stride(2),
            q5.stride(3),
            vol,
            WIN_T=win_t,
            WIN_H=win_h,
            WIN_W=win_w,
            W_VOL=vol,
            D=D,
        )
        return dq, dk, dv, None, None, None


def fused_3d_window_attention_training(q, k, v, win_t: int = 4, win_h: int = 4, win_w: int = 4):
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, v, win_t, win_h, win_w)
    return _Fused3DWindowAttnFn.apply(q, k, v, win_t, win_h, win_w)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_3d_window_attention", mutates_args=())
    def _compile_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        win_t: int,
        win_h: int,
        win_w: int,
    ) -> torch.Tensor:
        return fused_3d_window_attention_inference(q, k, v, win_t, win_h, win_w)

    @_compile_op.register_fake
    def _compile_op_fake(q, k, v, win_t, win_h, win_w):
        return torch.empty_like(q)


def fused_3d_window_attention_compile(q, k, v, win_t: int = 4, win_h: int = 4, win_w: int = 4):
    if hasattr(torch.library, "custom_op"):
        return _compile_op(q, k, v, win_t, win_h, win_w)
    return fused_3d_window_attention_inference(q, k, v, win_t, win_h, win_w)


fused_3d_window_attention = fused_3d_window_attention_inference
