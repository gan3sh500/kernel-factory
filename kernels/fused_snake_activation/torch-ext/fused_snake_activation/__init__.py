"""Fused Triton kernels for Snake / SnakeBeta Activation (BigVGAN / DAC / EnCodec) - 3 Modes."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_T": 256}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_T": 512}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_T": 1024}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_T": 2048}, num_warps=8, num_stages=2),
        ],
        key=["T"],
    )
    @triton.jit
    def _snake_fwd_kernel(
        x_ptr,
        a_ptr,
        b_ptr,
        y_ptr,
        T,
        C,
        stride_b,
        stride_c,
        eps,
        BLOCK_T: tl.constexpr,
    ):
        bc = tl.program_id(0)
        t_blk = tl.program_id(1)
        b_idx = bc // C
        c_idx = bc % C

        offs_t = t_blk * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = offs_t < T

        a = tl.load(a_ptr + c_idx).to(tl.float32)
        b = tl.load(b_ptr + c_idx).to(tl.float32)
        inv_b = 1.0 / (b + eps)

        base = b_idx * stride_b + c_idx * stride_c
        x = tl.load(x_ptr + base + offs_t, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        s = tl.sin(a * x)
        y = x + (s * s) * inv_b
        tl.store(y_ptr + base + offs_t, y, mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_T": 256}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_T": 512}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_T": 1024}, num_warps=8, num_stages=2),
        ],
        key=["T"],
        reset_to_zero=["da_partial_ptr", "db_partial_ptr"],
    )
    @triton.jit
    def _snake_bwd_kernel(
        dy_ptr,
        x_ptr,
        a_ptr,
        b_ptr,
        dx_ptr,
        da_partial_ptr,
        db_partial_ptr,
        T,
        C,
        stride_b,
        stride_c,
        stride_p_bc,
        eps,
        BLOCK_T: tl.constexpr,
    ):
        bc = tl.program_id(0)
        t_blk = tl.program_id(1)
        b_idx = bc // C
        c_idx = bc % C

        offs_t = t_blk * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = offs_t < T

        a = tl.load(a_ptr + c_idx).to(tl.float32)
        b = tl.load(b_ptr + c_idx).to(tl.float32)
        inv_b = 1.0 / (b + eps)

        base = b_idx * stride_b + c_idx * stride_c
        dy = tl.load(dy_ptr + base + offs_t, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        x = tl.load(x_ptr + base + offs_t, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

        ax = a * x
        s = tl.sin(ax)
        c = tl.cos(ax)
        sin2 = 2.0 * s * c

        # dy/dx = 1 + (a / (b + eps)) * sin(2 * a * x)
        dx = dy * (1.0 + (a * inv_b) * sin2)
        tl.store(dx_ptr + base + offs_t, dx, mask=mask)

        # dy/da = (x / (b + eps)) * sin(2 * a * x)
        # dy/db = -sin^2(a * x) / (b + eps)^2
        da_part = tl.sum(tl.where(mask, dy * (x * inv_b) * sin2, 0.0), axis=0)
        db_part = tl.sum(tl.where(mask, -dy * (s * s) * (inv_b * inv_b), 0.0), axis=0)
        tl.store(da_partial_ptr + bc * stride_p_bc + t_blk, da_part)
        tl.store(db_partial_ptr + bc * stride_p_bc + t_blk, db_part)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(x: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    af = alpha.float().view(1, -1, 1)
    bf = beta.float().view(1, -1, 1)
    s = torch.sin(af * xf)
    return (xf + (s * s) / (bf + eps)).to(orig_dtype)


def fused_snake_activation_inference(
    x: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    eps: float = 1e-9,
) -> torch.Tensor:
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, alpha, beta, eps)
    x_c = x.contiguous()
    a_c = alpha.contiguous()
    b_c = beta.contiguous()
    B, C, T = x_c.shape
    y = torch.empty_like(x_c)
    _snake_fwd_kernel[lambda meta: (B * C, triton.cdiv(T, meta["BLOCK_T"]))](
        x_c, a_c, b_c, y, T, C, x_c.stride(0), x_c.stride(1), eps
    )
    return y


class _FusedSnakeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor, eps: float):
        ctx.save_for_backward(x, alpha, beta)
        ctx.eps = eps
        return fused_snake_activation_inference(x, alpha, beta, eps)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, alpha, beta = ctx.saved_tensors
        dy_c, x_c, a_c, b_c = dy.contiguous(), x.contiguous(), alpha.contiguous(), beta.contiguous()
        B, C, T = x_c.shape
        dx = torch.empty_like(x_c)
        max_t_blocks = triton.cdiv(T, 256)
        da_partial = torch.zeros((B * C, max_t_blocks), device=x_c.device, dtype=torch.float32)
        db_partial = torch.zeros((B * C, max_t_blocks), device=x_c.device, dtype=torch.float32)
        _snake_bwd_kernel[lambda meta: (B * C, triton.cdiv(T, meta["BLOCK_T"]))](
            dy_c,
            x_c,
            a_c,
            b_c,
            dx,
            da_partial,
            db_partial,
            T,
            C,
            x_c.stride(0),
            x_c.stride(1),
            da_partial.stride(0),
            ctx.eps,
        )
        da = da_partial.view(B, C, max_t_blocks).sum(dim=(0, 2)).to(a_c.dtype)
        db = db_partial.view(B, C, max_t_blocks).sum(dim=(0, 2)).to(b_c.dtype)
        return dx, da, db, None


def fused_snake_activation_training(
    x: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    eps: float = 1e-9,
) -> torch.Tensor:
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, alpha, beta, eps)
    return _FusedSnakeFn.apply(x, alpha, beta, eps)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_snake_activation", mutates_args=())
    def _compile_op(x: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor, eps: float) -> torch.Tensor:
        return fused_snake_activation_inference(x, alpha, beta, eps)

    @_compile_op.register_fake
    def _compile_op_fake(x, alpha, beta, eps):
        return torch.empty_like(x)


def fused_snake_activation_compile(
    x: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    eps: float = 1e-9,
) -> torch.Tensor:
    if hasattr(torch.library, "custom_op"):
        return _compile_op(x, alpha, beta, eps)
    return fused_snake_activation_inference(x, alpha, beta, eps)


fused_snake_activation = fused_snake_activation_inference
