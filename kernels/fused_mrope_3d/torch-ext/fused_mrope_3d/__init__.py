"""Fused Triton kernels for 3D Multimodal RoPE (Qwen4-VL / LTX-2.5 / Wan2.2) - 3 Modes."""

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
        key=["HALF_D", "S0", "S1", "BACKWARD"],
    )
    @triton.jit
    def _fused_mrope_3d_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        qo_ptr,
        ko_ptr,
        H_q,
        stride_q_tok,
        stride_q_h,
        stride_k_tok,
        stride_k_h,
        stride_c_axis,
        stride_c_tok,
        HALF_D: tl.constexpr,
        S0: tl.constexpr,
        S1: tl.constexpr,
        BACKWARD: tl.constexpr,
    ):
        tok_idx = tl.program_id(0)
        head_idx = tl.program_id(1)
        offs = tl.arange(0, HALF_D)

        # Select (T, H, W) axis per channel without materializing concatenated cos/sin in HBM
        axis = tl.where(offs < S0, 0, tl.where(offs < (S0 + S1), 1, 2))
        cs_off = axis * stride_c_axis + tok_idx * stride_c_tok + offs
        cos = tl.load(cos_ptr + cs_off).to(tl.float32)
        sin = tl.load(sin_ptr + cs_off).to(tl.float32)
        if BACKWARD:
            sin = -sin

        is_q = head_idx < H_q
        if is_q:
            base = tok_idx * stride_q_tok + head_idx * stride_q_h
            x1 = tl.load(q_ptr + base + offs, eviction_policy="evict_first").to(tl.float32)
            x2 = tl.load(q_ptr + base + HALF_D + offs, eviction_policy="evict_first").to(tl.float32)
            tl.store(qo_ptr + base + offs, x1 * cos - x2 * sin)
            tl.store(qo_ptr + base + HALF_D + offs, x2 * cos + x1 * sin)
        else:
            kh = head_idx - H_q
            base = tok_idx * stride_k_tok + kh * stride_k_h
            x1 = tl.load(k_ptr + base + offs, eviction_policy="evict_first").to(tl.float32)
            x2 = tl.load(k_ptr + base + HALF_D + offs, eviction_policy="evict_first").to(tl.float32)
            tl.store(ko_ptr + base + offs, x1 * cos - x2 * sin)
            tl.store(ko_ptr + base + HALF_D + offs, x2 * cos + x1 * sin)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(q, k, cos, sin, mrope_section):
    s0, s1, s2 = mrope_section
    c = torch.cat([cos[0, :, :, :s0], cos[1, :, :, s0 : s0 + s1], cos[2, :, :, s0 + s1 : s0 + s1 + s2]], dim=-1).to(torch.float32)[:, :, None, :]
    s = torch.cat([sin[0, :, :, :s0], sin[1, :, :, s0 : s0 + s1], sin[2, :, :, s0 + s1 : s0 + s1 + s2]], dim=-1).to(torch.float32)[:, :, None, :]

    def _rot(x):
        dt = x.dtype
        xf = x.to(torch.float32)
        h = xf.shape[-1] // 2
        return torch.cat([xf[..., :h] * c - xf[..., h:] * s, xf[..., h:] * c + xf[..., :h] * s], dim=-1).to(dt)

    return _rot(q), _rot(k)


def _triton_mrope(q, k, cos, sin, mrope_section: tuple[int, int, int], backward: bool):
    B, L, H_q, D = q.shape
    H_k = k.shape[2]
    n_tok = B * L
    s0, s1, _ = mrope_section

    q_3d = q.contiguous().view(n_tok, H_q, D)
    k_3d = k.contiguous().view(n_tok, H_k, D)
    qo_3d = torch.empty_like(q_3d)
    ko_3d = torch.empty_like(k_3d)
    cos_3d = cos.contiguous().view(3, n_tok, D // 2)
    sin_3d = sin.contiguous().view(3, n_tok, D // 2)

    _fused_mrope_3d_kernel[(n_tok, H_q + H_k)](
        q_3d,
        k_3d,
        cos_3d,
        sin_3d,
        qo_3d,
        ko_3d,
        H_q,
        q_3d.stride(0),
        q_3d.stride(1),
        k_3d.stride(0),
        k_3d.stride(1),
        cos_3d.stride(0),
        cos_3d.stride(1),
        HALF_D=D // 2,
        S0=s0,
        S1=s1,
        BACKWARD=backward,
    )
    return qo_3d.view_as(q), ko_3d.view_as(k)


def fused_mrope_3d_inference(q, k, cos, sin, mrope_section: tuple[int, int, int] = (16, 24, 24)):
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, cos, sin, mrope_section)
    return _triton_mrope(q, k, cos, sin, mrope_section, backward=False)


class _FusedMRoPE3DFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin, mrope_section):
        ctx.save_for_backward(cos, sin)
        ctx.mrope_section = mrope_section
        return _triton_mrope(q, k, cos, sin, mrope_section, backward=False)

    @staticmethod
    def backward(ctx, dqo, dko):
        cos, sin = ctx.saved_tensors
        dq, dk = _triton_mrope(dqo, dko, cos, sin, ctx.mrope_section, backward=True)
        return dq, dk, None, None, None


def fused_mrope_3d_training(q, k, cos, sin, mrope_section: tuple[int, int, int] = (16, 24, 24)):
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, cos, sin, mrope_section)
    return _FusedMRoPE3DFn.apply(q, k, cos, sin, mrope_section)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_mrope_3d", mutates_args=())
    def _compile_op(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, s0: int, s1: int, s2: int) -> tuple[torch.Tensor, torch.Tensor]:
        return fused_mrope_3d_inference(q, k, cos, sin, (s0, s1, s2))

    @_compile_op.register_fake
    def _compile_op_fake(q, k, cos, sin, s0, s1, s2):
        return torch.empty_like(q), torch.empty_like(k)


def fused_mrope_3d_compile(q, k, cos, sin, mrope_section: tuple[int, int, int] = (16, 24, 24)):
    if hasattr(torch.library, "custom_op"):
        return _compile_op(q, k, cos, sin, mrope_section[0], mrope_section[1], mrope_section[2])
    return fused_mrope_3d_inference(q, k, cos, sin, mrope_section)


fused_mrope_3d = fused_mrope_3d_inference
