"""Fused Triton 2D Axial RoPE for Q and K (SigLIP-2 / Pixtral / FLUX / EVA-02) - 3 Modes."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=2, num_stages=1),
            triton.Config({}, num_warps=4, num_stages=2),
        ],
        key=["D_QTR"],
    )
    @triton.jit
    def _rope_2d_vit_kernel(
        q_ptr,
        k_ptr,
        ch_ptr,
        sh_ptr,
        cw_ptr,
        sw_ptr,
        qo_ptr,
        ko_ptr,
        L,
        grid_w,
        stride_bh,
        stride_l,
        stride_c,
        SIGN: tl.constexpr,
        D_QTR: tl.constexpr,
    ):
        bh = tl.program_id(0)
        l_idx = tl.program_id(1)

        h_pos = l_idx // grid_w
        w_pos = l_idx % grid_w
        offs = tl.arange(0, D_QTR)

        ch = tl.load(ch_ptr + h_pos * stride_c + offs).to(tl.float32)
        sh = tl.load(sh_ptr + h_pos * stride_c + offs).to(tl.float32) * SIGN
        cw = tl.load(cw_ptr + w_pos * stride_c + offs).to(tl.float32)
        sw = tl.load(sw_ptr + w_pos * stride_c + offs).to(tl.float32) * SIGN

        base = bh * stride_bh + l_idx * stride_l
        D2 = 2 * D_QTR

        # Rotate Q (height half + width half)
        qh1 = tl.load(q_ptr + base + offs, eviction_policy="evict_first").to(tl.float32)
        qh2 = tl.load(q_ptr + base + D_QTR + offs, eviction_policy="evict_first").to(tl.float32)
        tl.store(qo_ptr + base + offs, qh1 * ch - qh2 * sh)
        tl.store(qo_ptr + base + D_QTR + offs, qh2 * ch + qh1 * sh)

        qw1 = tl.load(q_ptr + base + D2 + offs, eviction_policy="evict_first").to(tl.float32)
        qw2 = tl.load(q_ptr + base + D2 + D_QTR + offs, eviction_policy="evict_first").to(tl.float32)
        tl.store(qo_ptr + base + D2 + offs, qw1 * cw - qw2 * sw)
        tl.store(qo_ptr + base + D2 + D_QTR + offs, qw2 * cw + qw1 * sw)

        # Rotate K (height half + width half)
        kh1 = tl.load(k_ptr + base + offs, eviction_policy="evict_first").to(tl.float32)
        kh2 = tl.load(k_ptr + base + D_QTR + offs, eviction_policy="evict_first").to(tl.float32)
        tl.store(ko_ptr + base + offs, kh1 * ch - kh2 * sh)
        tl.store(ko_ptr + base + D_QTR + offs, kh2 * ch + kh1 * sh)

        kw1 = tl.load(k_ptr + base + D2 + offs, eviction_policy="evict_first").to(tl.float32)
        kw2 = tl.load(k_ptr + base + D2 + D_QTR + offs, eviction_policy="evict_first").to(tl.float32)
        tl.store(ko_ptr + base + D2 + offs, kw1 * cw - kw2 * sw)
        tl.store(ko_ptr + base + D2 + D_QTR + offs, kw2 * cw + kw1 * sw)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(q, k, cos_h, sin_h, cos_w, sin_w, grid_h, grid_w):
    orig_dtype = q.dtype
    B, H, L, D = q.shape
    D2 = D // 2
    ch = cos_h.float().view(1, 1, grid_h, 1, D // 4).expand(1, 1, grid_h, grid_w, D // 4).reshape(1, 1, L, D // 4)
    sh = sin_h.float().view(1, 1, grid_h, 1, D // 4).expand(1, 1, grid_h, grid_w, D // 4).reshape(1, 1, L, D // 4)
    cw = cos_w.float().view(1, 1, 1, grid_w, D // 4).expand(1, 1, grid_h, grid_w, D // 4).reshape(1, 1, L, D // 4)
    sw = sin_w.float().view(1, 1, 1, grid_w, D // 4).expand(1, 1, grid_h, grid_w, D // 4).reshape(1, 1, L, D // 4)

    def rot(x, c, s):
        d2 = x.shape[-1] // 2
        return torch.cat([x[..., :d2] * c - x[..., d2:] * s, x[..., d2:] * c + x[..., :d2] * s], dim=-1)

    qf, kf = q.float(), k.float()
    qo = torch.cat([rot(qf[..., :D2], ch, sh), rot(qf[..., D2:], cw, sw)], dim=-1)
    ko = torch.cat([rot(kf[..., :D2], ch, sh), rot(kf[..., D2:], cw, sw)], dim=-1)
    return qo.to(orig_dtype), ko.to(orig_dtype)


def _launch_rope_2d(q, k, cos_h, sin_h, cos_w, sin_w, grid_w: int, sign: float):
    q_c, k_c = q.contiguous(), k.contiguous()
    ch_c, sh_c = cos_h.contiguous(), sin_h.contiguous()
    cw_c, sw_c = cos_w.contiguous(), sin_w.contiguous()
    B, H, L, D = q_c.shape
    BH = B * H
    qo, ko = torch.empty_like(q_c), torch.empty_like(k_c)
    _rope_2d_vit_kernel[(BH, L)](
        q_c.view(BH, L, D),
        k_c.view(BH, L, D),
        ch_c,
        sh_c,
        cw_c,
        sw_c,
        qo.view(BH, L, D),
        ko.view(BH, L, D),
        L,
        grid_w,
        L * D,
        D,
        ch_c.stride(0),
        SIGN=sign,
        D_QTR=D // 4,
    )
    return qo, ko


def fused_rope_2d_vit_inference(q, k, cos_h, sin_h, cos_w, sin_w, grid_h: int, grid_w: int):
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, cos_h, sin_h, cos_w, sin_w, grid_h, grid_w)
    return _launch_rope_2d(q, k, cos_h, sin_h, cos_w, sin_w, grid_w, sign=1.0)


class _FusedRoPE2DViTFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos_h, sin_h, cos_w, sin_w, grid_h: int, grid_w: int):
        ctx.save_for_backward(cos_h, sin_h, cos_w, sin_w)
        ctx.grid_w = grid_w
        return fused_rope_2d_vit_inference(q, k, cos_h, sin_h, cos_w, sin_w, grid_h, grid_w)

    @staticmethod
    def backward(ctx, dqo, dko):
        cos_h, sin_h, cos_w, sin_w = ctx.saved_tensors
        # Inverse 2D rotation is simply sign = -1.0
        dq, dk = _launch_rope_2d(dqo, dko, cos_h, sin_h, cos_w, sin_w, ctx.grid_w, sign=-1.0)
        return dq, dk, None, None, None, None, None, None


def fused_rope_2d_vit_training(q, k, cos_h, sin_h, cos_w, sin_w, grid_h: int, grid_w: int):
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, cos_h, sin_h, cos_w, sin_w, grid_h, grid_w)
    return _FusedRoPE2DViTFn.apply(q, k, cos_h, sin_h, cos_w, sin_w, grid_h, grid_w)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_rope_2d_vit", mutates_args=())
    def _compile_op(
        q: torch.Tensor,
        k: torch.Tensor,
        cos_h: torch.Tensor,
        sin_h: torch.Tensor,
        cos_w: torch.Tensor,
        sin_w: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return fused_rope_2d_vit_inference(q, k, cos_h, sin_h, cos_w, sin_w, grid_h, grid_w)

    @_compile_op.register_fake
    def _compile_op_fake(q, k, cos_h, sin_h, cos_w, sin_w, grid_h, grid_w):
        return torch.empty_like(q), torch.empty_like(k)


def fused_rope_2d_vit_compile(q, k, cos_h, sin_h, cos_w, sin_w, grid_h: int, grid_w: int):
    if hasattr(torch.library, "custom_op"):
        return _compile_op(q, k, cos_h, sin_h, cos_w, sin_w, grid_h, grid_w)
    return fused_rope_2d_vit_inference(q, k, cos_h, sin_h, cos_w, sin_w, grid_h, grid_w)


fused_rope_2d_vit = fused_rope_2d_vit_inference
