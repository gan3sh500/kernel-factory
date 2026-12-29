"""Fused Triton kernels for DeepSeek-V3/V3.2 MLA Decoupled RoPE + Concat - 3 Modes."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=2, num_stages=2),
            triton.Config({}, num_warps=4, num_stages=2),
        ],
        key=["D_NOPE", "HALF_PE"],
    )
    @triton.jit
    def _mla_qk_rope_fwd_kernel(
        qn_ptr,
        qp_ptr,
        kn_ptr,
        kp_ptr,
        cos_ptr,
        sin_ptr,
        qo_ptr,
        ko_ptr,
        L,
        H,
        stride_qn_tok,
        stride_qn_h,
        stride_qp_tok,
        stride_qp_h,
        stride_kp_tok,
        stride_qo_tok,
        stride_qo_h,
        stride_c_l,
        D_NOPE: tl.constexpr,
        HALF_PE: tl.constexpr,
    ):
        tok_idx = tl.program_id(0)
        h_idx = tl.program_id(1)
        pos_idx = tok_idx % L

        offs_n = tl.arange(0, D_NOPE)
        offs_p = tl.arange(0, HALF_PE)

        cos = tl.load(cos_ptr + pos_idx * stride_c_l + offs_p).to(tl.float32)
        sin = tl.load(sin_ptr + pos_idx * stride_c_l + offs_p).to(tl.float32)

        # Q: copy q_nope + rotate q_pe directly into contiguous q_out
        qn_off = tok_idx * stride_qn_tok + h_idx * stride_qn_h
        qp_off = tok_idx * stride_qp_tok + h_idx * stride_qp_h
        qo_off = tok_idx * stride_qo_tok + h_idx * stride_qo_h

        qn = tl.load(qn_ptr + qn_off + offs_n, eviction_policy="evict_first")
        tl.store(qo_ptr + qo_off + offs_n, qn)

        qp1 = tl.load(qp_ptr + qp_off + offs_p, eviction_policy="evict_first").to(tl.float32)
        qp2 = tl.load(qp_ptr + qp_off + HALF_PE + offs_p, eviction_policy="evict_first").to(tl.float32)
        tl.store(qo_ptr + qo_off + D_NOPE + offs_p, qp1 * cos - qp2 * sin)
        tl.store(qo_ptr + qo_off + D_NOPE + HALF_PE + offs_p, qp2 * cos + qp1 * sin)

        # K: copy k_nope + rotate shared k_pe (broadcast across H) directly into k_out
        kn = tl.load(kn_ptr + qn_off + offs_n, eviction_policy="evict_first")
        tl.store(ko_ptr + qo_off + offs_n, kn)

        kp_off = tok_idx * stride_kp_tok
        kp1 = tl.load(kp_ptr + kp_off + offs_p).to(tl.float32)
        kp2 = tl.load(kp_ptr + kp_off + HALF_PE + offs_p).to(tl.float32)
        tl.store(ko_ptr + qo_off + D_NOPE + offs_p, kp1 * cos - kp2 * sin)
        tl.store(ko_ptr + qo_off + D_NOPE + HALF_PE + offs_p, kp2 * cos + kp1 * sin)

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=2, num_stages=2),
            triton.Config({}, num_warps=4, num_stages=2),
        ],
        key=["D_NOPE", "HALF_PE"],
    )
    @triton.jit
    def _mla_qk_rope_bwd_kernel(
        dqo_ptr,
        dko_ptr,
        cos_ptr,
        sin_ptr,
        dqn_ptr,
        dqp_ptr,
        dkn_ptr,
        dkp_per_h_ptr,
        L,
        H,
        stride_qn_tok,
        stride_qn_h,
        stride_qp_tok,
        stride_qp_h,
        stride_qo_tok,
        stride_qo_h,
        stride_c_l,
        D_NOPE: tl.constexpr,
        HALF_PE: tl.constexpr,
    ):
        tok_idx = tl.program_id(0)
        h_idx = tl.program_id(1)
        pos_idx = tok_idx % L

        offs_n = tl.arange(0, D_NOPE)
        offs_p = tl.arange(0, HALF_PE)

        cos = tl.load(cos_ptr + pos_idx * stride_c_l + offs_p).to(tl.float32)
        sin = tl.load(sin_ptr + pos_idx * stride_c_l + offs_p).to(tl.float32)

        qn_off = tok_idx * stride_qn_tok + h_idx * stride_qn_h
        qp_off = tok_idx * stride_qp_tok + h_idx * stride_qp_h
        qo_off = tok_idx * stride_qo_tok + h_idx * stride_qo_h

        tl.store(dqn_ptr + qn_off + offs_n, tl.load(dqo_ptr + qo_off + offs_n, eviction_policy="evict_first"))
        tl.store(dkn_ptr + qn_off + offs_n, tl.load(dko_ptr + qo_off + offs_n, eviction_policy="evict_first"))

        # Inverse RoPE for q_pe and k_pe
        dq1 = tl.load(dqo_ptr + qo_off + D_NOPE + offs_p, eviction_policy="evict_first").to(tl.float32)
        dq2 = tl.load(dqo_ptr + qo_off + D_NOPE + HALF_PE + offs_p, eviction_policy="evict_first").to(tl.float32)
        tl.store(dqp_ptr + qp_off + offs_p, dq1 * cos + dq2 * sin)
        tl.store(dqp_ptr + qp_off + HALF_PE + offs_p, dq2 * cos - dq1 * sin)

        dk1 = tl.load(dko_ptr + qo_off + D_NOPE + offs_p, eviction_policy="evict_first").to(tl.float32)
        dk2 = tl.load(dko_ptr + qo_off + D_NOPE + HALF_PE + offs_p, eviction_policy="evict_first").to(tl.float32)
        tl.store(dkp_per_h_ptr + qp_off + offs_p, dk1 * cos + dk2 * sin)
        tl.store(dkp_per_h_ptr + qp_off + HALF_PE + offs_p, dk2 * cos - dk1 * sin)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(q_nope, q_pe, k_nope, k_pe, cos, sin):
    def _rot(x):
        dt = x.dtype
        xf = x.float()
        h = xf.shape[-1] // 2
        c, s = cos.float()[None, :, None, :], sin.float()[None, :, None, :]
        return torch.cat([xf[..., :h] * c - xf[..., h:] * s, xf[..., h:] * c + xf[..., :h] * s], dim=-1).to(dt)

    return torch.cat([q_nope, _rot(q_pe)], dim=-1), torch.cat([k_nope, _rot(k_pe).expand(-1, -1, q_nope.shape[2], -1)], dim=-1)


def _triton_forward(q_nope, q_pe, k_nope, k_pe, cos, sin):
    B, L, H, D_nope = q_nope.shape
    D_pe = q_pe.shape[-1]
    n_tok = B * L

    qn = q_nope.contiguous().view(n_tok, H, D_nope)
    qp = q_pe.contiguous().view(n_tok, H, D_pe)
    kn = k_nope.contiguous().view(n_tok, H, D_nope)
    kp = k_pe.contiguous().view(n_tok, D_pe)
    qo = torch.empty((n_tok, H, D_nope + D_pe), device=q_nope.device, dtype=q_nope.dtype)
    ko = torch.empty((n_tok, H, D_nope + D_pe), device=k_nope.device, dtype=k_nope.dtype)
    cos_c, sin_c = cos.contiguous(), sin.contiguous()

    _mla_qk_rope_fwd_kernel[(n_tok, H)](
        qn, qp, kn, kp, cos_c, sin_c, qo, ko,
        L, H,
        qn.stride(0), qn.stride(1),
        qp.stride(0), qp.stride(1),
        kp.stride(0),
        qo.stride(0), qo.stride(1),
        cos_c.stride(0),
        D_NOPE=D_nope, HALF_PE=D_pe // 2,
    )
    return qo.view(B, L, H, D_nope + D_pe), ko.view(B, L, H, D_nope + D_pe)


def fused_mla_qk_rope_inference(q_nope, q_pe, k_nope, k_pe, cos, sin):
    if not HAS_TRITON or not q_nope.is_cuda:
        return _pytorch_fallback(q_nope, q_pe, k_nope, k_pe, cos, sin)
    return _triton_forward(q_nope, q_pe, k_nope, k_pe, cos, sin)


class _FusedMLAQKRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_nope, q_pe, k_nope, k_pe, cos, sin):
        ctx.save_for_backward(cos, sin)
        ctx.dims = (q_nope.shape[-1], q_pe.shape[-1])
        return _triton_forward(q_nope, q_pe, k_nope, k_pe, cos, sin)

    @staticmethod
    def backward(ctx, dqo, dko):
        cos, sin = ctx.saved_tensors
        D_nope, D_pe = ctx.dims
        B, L, H, _ = dqo.shape
        n_tok = B * L

        dqo_c = dqo.contiguous().view(n_tok, H, D_nope + D_pe)
        dko_c = dko.contiguous().view(n_tok, H, D_nope + D_pe)
        dqn = torch.empty((n_tok, H, D_nope), device=dqo.device, dtype=dqo.dtype)
        dkn = torch.empty((n_tok, H, D_nope), device=dko.device, dtype=dko.dtype)
        dqp = torch.empty((n_tok, H, D_pe), device=dqo.device, dtype=dqo.dtype)
        dkp_h = torch.empty((n_tok, H, D_pe), device=dko.device, dtype=torch.float32)
        cos_c, sin_c = cos.contiguous(), sin.contiguous()

        _mla_qk_rope_bwd_kernel[(n_tok, H)](
            dqo_c, dko_c, cos_c, sin_c, dqn, dqp, dkn, dkp_h,
            L, H,
            dqn.stride(0), dqn.stride(1),
            dqp.stride(0), dqp.stride(1),
            dqo_c.stride(0), dqo_c.stride(1),
            cos_c.stride(0),
            D_NOPE=D_nope, HALF_PE=D_pe // 2,
        )
        dkp = dkp_h.sum(dim=1, keepdim=True).to(dko.dtype).view(B, L, 1, D_pe)
        return dqn.view(B, L, H, D_nope), dqp.view(B, L, H, D_pe), dkn.view(B, L, H, D_nope), dkp, None, None


def fused_mla_qk_rope_training(q_nope, q_pe, k_nope, k_pe, cos, sin):
    if not HAS_TRITON or not q_nope.is_cuda:
        return _pytorch_fallback(q_nope, q_pe, k_nope, k_pe, cos, sin)
    return _FusedMLAQKRoPEFn.apply(q_nope, q_pe, k_nope, k_pe, cos, sin)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_mla_qk_rope", mutates_args=())
    def _compile_op(q_nope: torch.Tensor, q_pe: torch.Tensor, k_nope: torch.Tensor, k_pe: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return fused_mla_qk_rope_inference(q_nope, q_pe, k_nope, k_pe, cos, sin)

    @_compile_op.register_fake
    def _compile_op_fake(q_nope, q_pe, k_nope, k_pe, cos, sin):
        B, L, H, D_nope = q_nope.shape
        D_pe = q_pe.shape[-1]
        return (
            torch.empty((B, L, H, D_nope + D_pe), device=q_nope.device, dtype=q_nope.dtype),
            torch.empty((B, L, H, D_nope + D_pe), device=k_nope.device, dtype=k_nope.dtype),
        )


def fused_mla_qk_rope_compile(q_nope, q_pe, k_nope, k_pe, cos, sin):
    if hasattr(torch.library, "custom_op"):
        return _compile_op(q_nope, q_pe, k_nope, k_pe, cos, sin)
    return fused_mla_qk_rope_inference(q_nope, q_pe, k_nope, k_pe, cos, sin)


fused_mla_qk_rope = fused_mla_qk_rope_inference
