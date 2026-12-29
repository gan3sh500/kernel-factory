"""Fused Triton kernels for Clamped SwiGLU (openai/gpt-oss-20b / gpt-oss-120b) - 3 Modes."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE": 512}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_SIZE": 1024}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_SIZE": 2048}, num_warps=8, num_stages=2),
        ],
        key=["n_elements"],
    )
    @triton.jit
    def _clamped_swiglu_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_elements,
        alpha,
        limit,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements

        g = tl.load(gate_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

        gc = tl.minimum(g, limit)
        uc = tl.minimum(tl.maximum(u, -limit), limit)
        glu = gc * tl.sigmoid(alpha * gc)
        y = glu * (uc + 1.0)
        tl.store(out_ptr + offs, y, mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE": 512}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_SIZE": 1024}, num_warps=8, num_stages=2),
        ],
        key=["n_elements"],
    )
    @triton.jit
    def _clamped_swiglu_bwd_kernel(
        dy_ptr,
        gate_ptr,
        up_ptr,
        dgate_ptr,
        dup_ptr,
        n_elements,
        alpha,
        limit,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements

        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

        gc = tl.minimum(g, limit)
        uc = tl.minimum(tl.maximum(u, -limit), limit)
        sig = tl.sigmoid(alpha * gc)
        glu = gc * sig

        # d(glu)/d(gc) = sig * (1 + alpha * gc * (1 - sig))
        dglu_dgc = sig * (1.0 + alpha * gc * (1.0 - sig))
        dgate = tl.where(g <= limit, dy * (uc + 1.0) * dglu_dgc, 0.0)
        dup = tl.where((u >= -limit) & (u <= limit), dy * glu, 0.0)

        tl.store(dgate_ptr + offs, dgate, mask=mask)
        tl.store(dup_ptr + offs, dup, mask=mask)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(gate, up, alpha: float, limit: float):
    dt = gate.dtype
    g = gate.float().clamp(max=limit)
    u = up.float().clamp(min=-limit, max=limit)
    return (g * torch.sigmoid(alpha * g) * (u + 1.0)).to(dt)


def fused_clamped_swiglu_inference(gate, up, alpha: float = 1.702, limit: float = 7.0):
    if not HAS_TRITON or not gate.is_cuda:
        return _pytorch_fallback(gate, up, alpha, limit)
    g_c, u_c = gate.contiguous(), up.contiguous()
    out = torch.empty_like(g_c)
    n = g_c.numel()
    _clamped_swiglu_fwd_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)](
        g_c, u_c, out, n, alpha, limit
    )
    return out


class _FusedClampedSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up, alpha: float, limit: float):
        ctx.save_for_backward(gate, up)
        ctx.alpha = alpha
        ctx.limit = limit
        return fused_clamped_swiglu_inference(gate, up, alpha, limit)

    @staticmethod
    def backward(ctx, dy):
        gate, up = ctx.saved_tensors
        dy_c, g_c, u_c = dy.contiguous(), gate.contiguous(), up.contiguous()
        dg, du = torch.empty_like(g_c), torch.empty_like(u_c)
        n = g_c.numel()
        _clamped_swiglu_bwd_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)](
            dy_c, g_c, u_c, dg, du, n, ctx.alpha, ctx.limit
        )
        return dg, du, None, None


def fused_clamped_swiglu_training(gate, up, alpha: float = 1.702, limit: float = 7.0):
    if not HAS_TRITON or not gate.is_cuda:
        return _pytorch_fallback(gate, up, alpha, limit)
    return _FusedClampedSwiGLUFn.apply(gate, up, alpha, limit)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_clamped_swiglu", mutates_args=())
    def _compile_op(gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
        return fused_clamped_swiglu_inference(gate, up, alpha, limit)

    @_compile_op.register_fake
    def _compile_op_fake(gate, up, alpha, limit):
        return torch.empty_like(gate)


def fused_clamped_swiglu_compile(gate, up, alpha: float = 1.702, limit: float = 7.0):
    if hasattr(torch.library, "custom_op"):
        return _compile_op(gate, up, alpha, limit)
    return fused_clamped_swiglu_inference(gate, up, alpha, limit)


fused_clamped_swiglu = fused_clamped_swiglu_inference
