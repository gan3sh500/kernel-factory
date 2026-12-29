"""Fused Triton kernels for AdaLN-Zero (DiT / Flux / Wan2.2 / LTX-2.5 / Qwen-Image-2.1) - 3 Modes."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"ROWS_PER_BLOCK": 1}, num_warps=4, num_stages=2),
            triton.Config({"ROWS_PER_BLOCK": 4}, num_warps=4, num_stages=2),
            triton.Config({"ROWS_PER_BLOCK": 4}, num_warps=8, num_stages=2),
            triton.Config({"ROWS_PER_BLOCK": 8}, num_warps=8, num_stages=2),
        ],
        key=["D", "SAVE_STATS"],
    )
    @triton.jit
    def _fused_adaln_zero_fwd_kernel(
        x_ptr,
        scale_ptr,
        shift_ptr,
        y_ptr,
        mean_ptr,
        rstd_ptr,
        L,
        stride_x_b,
        stride_x_l,
        stride_s_b,
        D,
        eps,
        SAVE_STATS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
    ):
        row_block = tl.program_id(0)
        b = tl.program_id(1)

        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < D

        # Load per-batch scale & shift once into registers
        scale = tl.load(scale_ptr + b * stride_s_b + offs, mask=mask, other=0.0).to(tl.float32)
        shift = tl.load(shift_ptr + b * stride_s_b + offs, mask=mask, other=0.0).to(tl.float32)
        one_plus_scale = 1.0 + scale

        x_b = x_ptr + b * stride_x_b
        y_b = y_ptr + b * stride_x_b
        row_start = row_block * ROWS_PER_BLOCK

        for r in range(ROWS_PER_BLOCK):
            l_idx = row_start + r
            if l_idx < L:
                off = l_idx * stride_x_l + offs
                x = tl.load(x_b + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                mean = tl.sum(x, axis=0) / D
                diff = tl.where(mask, x - mean, 0.0)
                var = tl.sum(diff * diff, axis=0) / D
                rstd = tl.rsqrt(var + eps)
                if SAVE_STATS:
                    stat_idx = b * L + l_idx
                    tl.store(mean_ptr + stat_idx, mean)
                    tl.store(rstd_ptr + stat_idx, rstd)
                y = (diff * rstd) * one_plus_scale + shift
                tl.store(y_b + off, y, mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({"ROWS_PER_BLOCK": 4}, num_warps=4, num_stages=2),
            triton.Config({"ROWS_PER_BLOCK": 4}, num_warps=8, num_stages=2),
            triton.Config({"ROWS_PER_BLOCK": 8}, num_warps=8, num_stages=2),
        ],
        key=["D"],
        reset_to_zero=["dscale_partial_ptr", "dshift_partial_ptr"],
    )
    @triton.jit
    def _fused_adaln_zero_bwd_kernel(
        dy_ptr,
        x_ptr,
        scale_ptr,
        mean_ptr,
        rstd_ptr,
        dx_ptr,
        dscale_partial_ptr,
        dshift_partial_ptr,
        L,
        stride_x_b,
        stride_x_l,
        stride_s_b,
        stride_dp_b,
        stride_dp_rb,
        D,
        BLOCK_SIZE: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
    ):
        row_block = tl.program_id(0)
        b = tl.program_id(1)

        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < D
        one_plus_scale = 1.0 + tl.load(scale_ptr + b * stride_s_b + offs, mask=mask, other=0.0).to(tl.float32)

        dscale_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        dshift_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

        x_b = x_ptr + b * stride_x_b
        dy_b = dy_ptr + b * stride_x_b
        dx_b = dx_ptr + b * stride_x_b
        row_start = row_block * ROWS_PER_BLOCK

        for r in range(ROWS_PER_BLOCK):
            l_idx = row_start + r
            if l_idx < L:
                off = l_idx * stride_x_l + offs
                dy = tl.load(dy_b + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                x = tl.load(x_b + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                stat_idx = b * L + l_idx
                mean = tl.load(mean_ptr + stat_idx)
                rstd = tl.load(rstd_ptr + stat_idx)

                x_hat = tl.where(mask, (x - mean) * rstd, 0.0)
                dscale_acc += dy * x_hat
                dshift_acc += dy

                dy_s = tl.where(mask, dy * one_plus_scale, 0.0)
                c1 = tl.sum(dy_s, axis=0) / D
                c2 = tl.sum(dy_s * x_hat, axis=0) / D
                dx = rstd * (dy_s - c1 - x_hat * c2)
                tl.store(dx_b + off, dx, mask=mask)

        dp_off = b * stride_dp_b + row_block * stride_dp_rb + offs
        tl.store(dscale_partial_ptr + dp_off, dscale_acc, mask=mask)
        tl.store(dshift_partial_ptr + dp_off, dshift_acc, mask=mask)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(x, scale, shift, eps: float):
    dtype = x.dtype
    xf = x.to(torch.float32)
    normed = F.layer_norm(xf, (xf.shape[-1],), eps=eps)
    return (normed * (1.0 + scale.to(torch.float32)[:, None, :]) + shift.to(torch.float32)[:, None, :]).to(dtype)


def _triton_forward(x, scale, shift, eps: float, save_stats: bool):
    B, L, D = x.shape
    x_c = x.contiguous()
    s_c = scale.contiguous()
    sh_c = shift.contiguous()
    y = torch.empty_like(x_c)
    block_size = triton.next_power_of_2(D)

    mean = torch.empty((B * L,), device=x.device, dtype=torch.float32) if save_stats else x_c
    rstd = torch.empty((B * L,), device=x.device, dtype=torch.float32) if save_stats else x_c

    grid = lambda meta: (triton.cdiv(L, meta["ROWS_PER_BLOCK"]), B)
    _fused_adaln_zero_fwd_kernel[grid](
        x_c,
        s_c,
        sh_c,
        y,
        mean,
        rstd,
        L,
        x_c.stride(0),
        x_c.stride(1),
        s_c.stride(0),
        D,
        eps,
        SAVE_STATS=save_stats,
        BLOCK_SIZE=block_size,
    )
    return y, (mean if save_stats else None), (rstd if save_stats else None)


# 1. INFERENCE MODE
def fused_adaln_zero_inference(x, scale, shift, eps: float = 1e-6):
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, scale, shift, eps)
    y, _, _ = _triton_forward(x, scale, shift, eps, save_stats=False)
    return y


# 2. TRAINING MODE
class _FusedAdaLNZeroFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, shift, eps: float):
        y, mean, rstd = _triton_forward(x, scale, shift, eps, save_stats=True)
        ctx.save_for_backward(x, scale, mean, rstd)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, scale, mean, rstd = ctx.saved_tensors
        B, L, D = x.shape
        x_c = x.contiguous()
        dy_c = dy.contiguous()
        s_c = scale.contiguous()
        dx = torch.empty_like(x_c)
        block_size = triton.next_power_of_2(D)

        max_rb = (L + 3) // 4
        dscale_p = torch.zeros((B, max_rb, D), device=x.device, dtype=torch.float32)
        dshift_p = torch.zeros((B, max_rb, D), device=x.device, dtype=torch.float32)

        grid = lambda meta: (triton.cdiv(L, meta["ROWS_PER_BLOCK"]), B)
        _fused_adaln_zero_bwd_kernel[grid](
            dy_c,
            x_c,
            s_c,
            mean,
            rstd,
            dx,
            dscale_p,
            dshift_p,
            L,
            x_c.stride(0),
            x_c.stride(1),
            s_c.stride(0),
            dscale_p.stride(0),
            dscale_p.stride(1),
            D,
            BLOCK_SIZE=block_size,
        )
        dscale = dscale_p.sum(dim=1).to(scale.dtype)
        dshift = dshift_p.sum(dim=1).to(scale.dtype)
        return dx, dscale, dshift, None


def fused_adaln_zero_training(x, scale, shift, eps: float = 1e-6):
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, scale, shift, eps)
    return _FusedAdaLNZeroFn.apply(x, scale, shift, eps)


# 3. COMPILE MODE
if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_adaln_zero", mutates_args=())
    def _compile_op(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float) -> torch.Tensor:
        return fused_adaln_zero_inference(x, scale, shift, eps)

    @_compile_op.register_fake
    def _compile_op_fake(x, scale, shift, eps):
        return torch.empty_like(x)


def fused_adaln_zero_compile(x, scale, shift, eps: float = 1e-6):
    if hasattr(torch.library, "custom_op"):
        return _compile_op(x, scale, shift, eps)
    return fused_adaln_zero_inference(x, scale, shift, eps)


fused_adaln_zero = fused_adaln_zero_inference
