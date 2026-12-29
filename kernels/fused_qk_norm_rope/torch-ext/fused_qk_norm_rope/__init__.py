"""Fused Triton kernels for QK-RMSNorm + RoPE (Inference, Training, Compile)."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=1, num_stages=2),
            triton.Config({}, num_warps=2, num_stages=2),
            triton.Config({}, num_warps=4, num_stages=2),
        ],
        key=["HALF_D", "SAVE_RSTD"],
    )
    @triton.jit
    def _fused_qk_norm_rope_fwd_kernel(
        q_ptr,
        k_ptr,
        qw_ptr,
        kw_ptr,
        cos_ptr,
        sin_ptr,
        qo_ptr,
        ko_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        L,
        H_q,
        H_k,
        stride_q_tok,
        stride_q_h,
        stride_k_tok,
        stride_k_h,
        stride_cos_l,
        eps,
        HALF_D: tl.constexpr,
        SAVE_RSTD: tl.constexpr,
    ):
        tok_idx = tl.program_id(0)
        head_idx = tl.program_id(1)
        pos_idx = tok_idx % L

        offs = tl.arange(0, HALF_D)
        cos = tl.load(cos_ptr + pos_idx * stride_cos_l + offs).to(tl.float32)
        sin = tl.load(sin_ptr + pos_idx * stride_cos_l + offs).to(tl.float32)

        is_q = head_idx < H_q
        if is_q:
            base = tok_idx * stride_q_tok + head_idx * stride_q_h
            x1 = tl.load(q_ptr + base + offs, eviction_policy="evict_first").to(tl.float32)
            x2 = tl.load(q_ptr + base + HALF_D + offs, eviction_policy="evict_first").to(tl.float32)
            w1 = tl.load(qw_ptr + offs).to(tl.float32)
            w2 = tl.load(qw_ptr + HALF_D + offs).to(tl.float32)
        else:
            kh = head_idx - H_q
            base = tok_idx * stride_k_tok + kh * stride_k_h
            x1 = tl.load(k_ptr + base + offs, eviction_policy="evict_first").to(tl.float32)
            x2 = tl.load(k_ptr + base + HALF_D + offs, eviction_policy="evict_first").to(tl.float32)
            w1 = tl.load(kw_ptr + offs).to(tl.float32)
            w2 = tl.load(kw_ptr + HALF_D + offs).to(tl.float32)

        mean_sq = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / (2.0 * HALF_D)
        rstd = tl.rsqrt(mean_sq + eps)

        n1 = x1 * rstd * w1
        n2 = x2 * rstd * w2

        o1 = n1 * cos - n2 * sin
        o2 = n2 * cos + n1 * sin

        if is_q:
            tl.store(qo_ptr + base + offs, o1)
            tl.store(qo_ptr + base + HALF_D + offs, o2)
            if SAVE_RSTD:
                tl.store(q_rstd_ptr + tok_idx * H_q + head_idx, rstd)
        else:
            kh = head_idx - H_q
            tl.store(ko_ptr + base + offs, o1)
            tl.store(ko_ptr + base + HALF_D + offs, o2)
            if SAVE_RSTD:
                tl.store(k_rstd_ptr + tok_idx * H_k + kh, rstd)

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=1, num_stages=2),
            triton.Config({}, num_warps=2, num_stages=2),
            triton.Config({}, num_warps=4, num_stages=2),
        ],
        key=["HALF_D"],
    )
    @triton.jit
    def _fused_qk_norm_rope_bwd_kernel(
        dqo_ptr,
        dko_ptr,
        q_ptr,
        k_ptr,
        qw_ptr,
        kw_ptr,
        cos_ptr,
        sin_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        dq_ptr,
        dk_ptr,
        dqw_partial_ptr,
        dkw_partial_ptr,
        L,
        H_q,
        H_k,
        stride_q_tok,
        stride_q_h,
        stride_k_tok,
        stride_k_h,
        stride_cos_l,
        HALF_D: tl.constexpr,
    ):
        tok_idx = tl.program_id(0)
        head_idx = tl.program_id(1)
        pos_idx = tok_idx % L

        offs = tl.arange(0, HALF_D)
        cos = tl.load(cos_ptr + pos_idx * stride_cos_l + offs).to(tl.float32)
        sin = tl.load(sin_ptr + pos_idx * stride_cos_l + offs).to(tl.float32)

        is_q = head_idx < H_q
        if is_q:
            base = tok_idx * stride_q_tok + head_idx * stride_q_h
            do1 = tl.load(dqo_ptr + base + offs, eviction_policy="evict_first").to(tl.float32)
            do2 = tl.load(dqo_ptr + base + HALF_D + offs, eviction_policy="evict_first").to(tl.float32)
            x1 = tl.load(q_ptr + base + offs, eviction_policy="evict_first").to(tl.float32)
            x2 = tl.load(q_ptr + base + HALF_D + offs, eviction_policy="evict_first").to(tl.float32)
            w1 = tl.load(qw_ptr + offs).to(tl.float32)
            w2 = tl.load(qw_ptr + HALF_D + offs).to(tl.float32)
            rstd = tl.load(q_rstd_ptr + tok_idx * H_q + head_idx)
        else:
            kh = head_idx - H_q
            base = tok_idx * stride_k_tok + kh * stride_k_h
            do1 = tl.load(dko_ptr + base + offs, eviction_policy="evict_first").to(tl.float32)
            do2 = tl.load(dko_ptr + base + HALF_D + offs, eviction_policy="evict_first").to(tl.float32)
            x1 = tl.load(k_ptr + base + offs, eviction_policy="evict_first").to(tl.float32)
            x2 = tl.load(k_ptr + base + HALF_D + offs, eviction_policy="evict_first").to(tl.float32)
            w1 = tl.load(kw_ptr + offs).to(tl.float32)
            w2 = tl.load(kw_ptr + HALF_D + offs).to(tl.float32)
            rstd = tl.load(k_rstd_ptr + tok_idx * H_k + kh)

        # Inverse RoPE on gradient: [do1*cos + do2*sin, do2*cos - do1*sin]
        dn1 = do1 * cos + do2 * sin
        dn2 = do2 * cos - do1 * sin

        # RMSNorm backward
        xh1 = x1 * rstd
        xh2 = x2 * rstd
        dw1 = dn1 * xh1
        dw2 = dn2 * xh2

        dnw1 = dn1 * w1
        dnw2 = dn2 * w2
        c = (tl.sum(dnw1 * xh1, axis=0) + tl.sum(dnw2 * xh2, axis=0)) / (2.0 * HALF_D)
        dx1 = rstd * (dnw1 - xh1 * c)
        dx2 = rstd * (dnw2 - xh2 * c)

        if is_q:
            tl.store(dq_ptr + base + offs, dx1)
            tl.store(dq_ptr + base + HALF_D + offs, dx2)
            dw_base = (tok_idx * H_q + head_idx) * (2 * HALF_D)
            tl.store(dqw_partial_ptr + dw_base + offs, dw1)
            tl.store(dqw_partial_ptr + dw_base + HALF_D + offs, dw2)
        else:
            kh = head_idx - H_q
            tl.store(dk_ptr + base + offs, dx1)
            tl.store(dk_ptr + base + HALF_D + offs, dx2)
            dw_base = (tok_idx * H_k + kh) * (2 * HALF_D)
            tl.store(dkw_partial_ptr + dw_base + offs, dw1)
            tl.store(dkw_partial_ptr + dw_base + HALF_D + offs, dw2)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(q, k, q_weight, k_weight, cos, sin, eps: float):
    def _norm_rope(x, w):
        dtype = x.dtype
        xf = x.to(torch.float32)
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.to(torch.float32)
        half = xf.shape[-1] // 2
        x1, x2 = xf[..., :half], xf[..., half:]
        c = cos.to(torch.float32)[None, :, None, :]
        s = sin.to(torch.float32)[None, :, None, :]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(dtype)

    return _norm_rope(q, q_weight), _norm_rope(k, k_weight)


def _triton_forward(q, k, q_weight, k_weight, cos, sin, eps: float, save_rstd: bool):
    B, L, H_q, D = q.shape
    H_k = k.shape[2]
    n_tok = B * L

    q_3d = q.contiguous().view(n_tok, H_q, D)
    k_3d = k.contiguous().view(n_tok, H_k, D)
    qo_3d = torch.empty_like(q_3d)
    ko_3d = torch.empty_like(k_3d)

    q_rstd = torch.empty((n_tok, H_q), device=q.device, dtype=torch.float32) if save_rstd else q_3d
    k_rstd = torch.empty((n_tok, H_k), device=k.device, dtype=torch.float32) if save_rstd else k_3d

    cos_2d = cos.contiguous()
    sin_2d = sin.contiguous()

    grid = (n_tok, H_q + H_k)
    _fused_qk_norm_rope_fwd_kernel[grid](
        q_3d,
        k_3d,
        q_weight.contiguous(),
        k_weight.contiguous(),
        cos_2d,
        sin_2d,
        qo_3d,
        ko_3d,
        q_rstd,
        k_rstd,
        L,
        H_q,
        H_k,
        q_3d.stride(0),
        q_3d.stride(1),
        k_3d.stride(0),
        k_3d.stride(1),
        cos_2d.stride(0),
        eps,
        HALF_D=D // 2,
        SAVE_RSTD=save_rstd,
    )
    return qo_3d.view_as(q), ko_3d.view_as(k), (q_rstd if save_rstd else None), (k_rstd if save_rstd else None)


# 1. INFERENCE MODE
def fused_qk_norm_rope_inference(q, k, q_weight, k_weight, cos, sin, eps: float = 1e-6):
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, q_weight, k_weight, cos, sin, eps)
    qo, ko, _, _ = _triton_forward(q, k, q_weight, k_weight, cos, sin, eps, save_rstd=False)
    return qo, ko


# 2. TRAINING MODE
class _FusedQKNormRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, q_weight, k_weight, cos, sin, eps: float):
        qo, ko, q_rstd, k_rstd = _triton_forward(q, k, q_weight, k_weight, cos, sin, eps, save_rstd=True)
        ctx.save_for_backward(q, k, q_weight, k_weight, cos, sin, q_rstd, k_rstd)
        return qo, ko

    @staticmethod
    def backward(ctx, dqo, dko):
        q, k, q_weight, k_weight, cos, sin, q_rstd, k_rstd = ctx.saved_tensors
        B, L, H_q, D = q.shape
        H_k = k.shape[2]
        n_tok = B * L

        q_3d = q.contiguous().view(n_tok, H_q, D)
        k_3d = k.contiguous().view(n_tok, H_k, D)
        dqo_3d = dqo.contiguous().view(n_tok, H_q, D)
        dko_3d = dko.contiguous().view(n_tok, H_k, D)
        dq_3d = torch.empty_like(q_3d)
        dk_3d = torch.empty_like(k_3d)
        dqw_partial = torch.empty((n_tok * H_q, D), device=q.device, dtype=torch.float32)
        dkw_partial = torch.empty((n_tok * H_k, D), device=k.device, dtype=torch.float32)
        cos_2d = cos.contiguous()
        sin_2d = sin.contiguous()

        grid = (n_tok, H_q + H_k)
        _fused_qk_norm_rope_bwd_kernel[grid](
            dqo_3d,
            dko_3d,
            q_3d,
            k_3d,
            q_weight.contiguous(),
            k_weight.contiguous(),
            cos_2d,
            sin_2d,
            q_rstd,
            k_rstd,
            dq_3d,
            dk_3d,
            dqw_partial,
            dkw_partial,
            L,
            H_q,
            H_k,
            q_3d.stride(0),
            q_3d.stride(1),
            k_3d.stride(0),
            k_3d.stride(1),
            cos_2d.stride(0),
            HALF_D=D // 2,
        )
        dqw = dqw_partial.sum(dim=0).to(q_weight.dtype)
        dkw = dkw_partial.sum(dim=0).to(k_weight.dtype)
        return dq_3d.view_as(q), dk_3d.view_as(k), dqw, dkw, None, None, None


def fused_qk_norm_rope_training(q, k, q_weight, k_weight, cos, sin, eps: float = 1e-6):
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, q_weight, k_weight, cos, sin, eps)
    return _FusedQKNormRopeFn.apply(q, k, q_weight, k_weight, cos, sin, eps)


# 3. COMPILE MODE
if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_qk_norm_rope", mutates_args=())
    def _compile_op(
        q: torch.Tensor,
        k: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return fused_qk_norm_rope_inference(q, k, q_weight, k_weight, cos, sin, eps)

    @_compile_op.register_fake
    def _compile_op_fake(q, k, q_weight, k_weight, cos, sin, eps):
        return torch.empty_like(q), torch.empty_like(k)


def fused_qk_norm_rope_compile(q, k, q_weight, k_weight, cos, sin, eps: float = 1e-6):
    if hasattr(torch.library, "custom_op"):
        return _compile_op(q, k, q_weight, k_weight, cos, sin, eps)
    return fused_qk_norm_rope_inference(q, k, q_weight, k_weight, cos, sin, eps)


fused_qk_norm_rope = fused_qk_norm_rope_inference
