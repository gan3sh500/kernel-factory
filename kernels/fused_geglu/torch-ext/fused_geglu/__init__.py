"""Fused Triton GeGLU (Gemma-2/3/4 / FLUX / SD3.5 / T5) - 3 Modes."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE": 512}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_SIZE": 1024}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_SIZE": 2048}, num_warps=8, num_stages=2),
        ],
        key=["n_elements"],
    )
    @triton.jit
    def _geglu_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements

        g = tl.load(gate_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

        # gelu_tanh(g) = 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3)))
        k = 0.7978845608028654  # sqrt(2 / pi)
        inner = k * (g + 0.044715 * g * g * g)
        # tanh(x) = 2 * sigmoid(2*x) - 1
        t = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
        gelu = 0.5 * g * (1.0 + t)
        tl.store(out_ptr + offs, gelu * u, mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE": 512}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_SIZE": 2048}, num_warps=8, num_stages=2),
        ],
        key=["n_elements"],
    )
    @triton.jit
    def _geglu_bwd_kernel(
        dy_ptr,
        gate_ptr,
        up_ptr,
        dgate_ptr,
        dup_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements

        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

        k = 0.7978845608028654
        g2 = g * g
        inner = k * (g + 0.044715 * g2 * g)
        t = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
        gelu = 0.5 * g * (1.0 + t)
        # d(gelu)/dg = 0.5 * (1 + t) + 0.5 * g * (1 - t^2) * k * (1 + 3 * 0.044715 * g^2)
        dgelu = 0.5 * (1.0 + t) + 0.5 * g * (1.0 - t * t) * k * (1.0 + 0.134145 * g2)

        tl.store(dgate_ptr + offs, dy * u * dgelu, mask=mask)
        tl.store(dup_ptr + offs, dy * gelu, mask=mask)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return (F.gelu(gate.float(), approximate="tanh") * up.float()).to(gate.dtype)


def fused_geglu_inference(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if not HAS_TRITON or not gate.is_cuda:
        return _pytorch_fallback(gate, up)
    g_c, u_c = gate.contiguous(), up.contiguous()
    out = torch.empty_like(g_c)
    n = g_c.numel()
    _geglu_fwd_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)](g_c, u_c, out, n)
    return out


class _FusedGeGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor):
        ctx.save_for_backward(gate, up)
        return fused_geglu_inference(gate, up)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        gate, up = ctx.saved_tensors
        dy_c, g_c, u_c = dy.contiguous(), gate.contiguous(), up.contiguous()
        dg, du = torch.empty_like(g_c), torch.empty_like(u_c)
        n = g_c.numel()
        _geglu_bwd_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)](dy_c, g_c, u_c, dg, du, n)
        return dg, du


def fused_geglu_training(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if not HAS_TRITON or not gate.is_cuda:
        return _pytorch_fallback(gate, up)
    return _FusedGeGLUFn.apply(gate, up)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_geglu", mutates_args=())
    def _compile_op(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return fused_geglu_inference(gate, up)

    @_compile_op.register_fake
    def _compile_op_fake(gate, up):
        return torch.empty_like(gate)


def fused_geglu_compile(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if hasattr(torch.library, "custom_op"):
        return _compile_op(gate, up)
    return fused_geglu_inference(gate, up)


fused_geglu = fused_geglu_inference
