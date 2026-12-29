"""Fused Triton kernels for GroupNorm + SiLU (VAE Decoder: Flux / SDXL / Wan2.2 / LTX-2.5) - 3 Modes."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_HW": 256}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_HW": 512}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_HW": 512}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_HW": 1024}, num_warps=8, num_stages=2),
        ],
        key=["C_PER_G", "HW", "SAVE_STATS"],
    )
    @triton.jit
    def _group_norm_silu_fwd_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        y_ptr,
        mean_ptr,
        rstd_ptr,
        HW,
        G,
        stride_b,
        stride_c,
        eps,
        C_PER_G: tl.constexpr,
        SAVE_STATS: tl.constexpr,
        BLOCK_HW: tl.constexpr,
    ):
        bg = tl.program_id(0)
        b_idx = bg // G
        g_idx = bg % G
        c_start = g_idx * C_PER_G
        x_b = x_ptr + b_idx * stride_b
        y_b = y_ptr + b_idx * stride_b

        # Pass 1: mean and variance across (C_PER_G, HW)
        sum_x = tl.zeros((), dtype=tl.float32)
        sum_x2 = tl.zeros((), dtype=tl.float32)
        for c in range(C_PER_G):
            c_off = (c_start + c) * stride_c
            for hw_start in range(0, HW, BLOCK_HW):
                offs = hw_start + tl.arange(0, BLOCK_HW)
                mask = offs < HW
                val = tl.load(x_b + c_off + offs, mask=mask, other=0.0).to(tl.float32)
                sum_x += tl.sum(val, axis=0)
                sum_x2 += tl.sum(val * val, axis=0)

        n_elems = C_PER_G * HW
        mean = sum_x / n_elems
        var = tl.maximum(sum_x2 / n_elems - mean * mean, 0.0)
        rstd = tl.rsqrt(var + eps)
        if SAVE_STATS:
            tl.store(mean_ptr + bg, mean)
            tl.store(rstd_ptr + bg, rstd)

        # Pass 2: normalize + affine + SiLU in 1 fused write
        for c in range(C_PER_G):
            c_abs = c_start + c
            c_off = c_abs * stride_c
            w = tl.load(w_ptr + c_abs).to(tl.float32)
            bias = tl.load(b_ptr + c_abs).to(tl.float32)
            for hw_start in range(0, HW, BLOCK_HW):
                offs = hw_start + tl.arange(0, BLOCK_HW)
                mask = offs < HW
                val = tl.load(x_b + c_off + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                z = (val - mean) * rstd * w + bias
                y = z * tl.sigmoid(z)
                tl.store(y_b + c_off + offs, y, mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_HW": 256}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_HW": 512}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_HW": 512}, num_warps=8, num_stages=1),
        ],
        key=["C_PER_G", "HW"],
    )
    @triton.jit
    def _group_norm_silu_bwd_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        b_ptr,
        mean_ptr,
        rstd_ptr,
        dx_ptr,
        dw_b_ptr,
        db_b_ptr,
        HW,
        G,
        stride_b,
        stride_c,
        stride_dw_b,
        C_PER_G: tl.constexpr,
        BLOCK_HW: tl.constexpr,
    ):
        bg = tl.program_id(0)
        b_idx = bg // G
        g_idx = bg % G
        c_start = g_idx * C_PER_G
        x_b = x_ptr + b_idx * stride_b
        dy_b = dy_ptr + b_idx * stride_b
        dx_b = dx_ptr + b_idx * stride_b

        mean = tl.load(mean_ptr + bg)
        rstd = tl.load(rstd_ptr + bg)

        # Pass 1: accumulate per-channel dw, db and group-level c1, c2
        c1 = tl.zeros((), dtype=tl.float32)
        c2 = tl.zeros((), dtype=tl.float32)
        for c in range(C_PER_G):
            c_abs = c_start + c
            c_off = c_abs * stride_c
            w = tl.load(w_ptr + c_abs).to(tl.float32)
            bias = tl.load(b_ptr + c_abs).to(tl.float32)
            dw_c = tl.zeros((), dtype=tl.float32)
            db_c = tl.zeros((), dtype=tl.float32)
            for hw_start in range(0, HW, BLOCK_HW):
                offs = hw_start + tl.arange(0, BLOCK_HW)
                mask = offs < HW
                val = tl.load(x_b + c_off + offs, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(dy_b + c_off + offs, mask=mask, other=0.0).to(tl.float32)
                x_hat = (val - mean) * rstd
                z = x_hat * w + bias
                sig = tl.sigmoid(z)
                dz = tl.where(mask, dy * sig * (1.0 + z * (1.0 - sig)), 0.0)
                dw_c += tl.sum(dz * x_hat, axis=0)
                db_c += tl.sum(dz, axis=0)
                dz_w = dz * w
                c1 += tl.sum(dz_w, axis=0)
                c2 += tl.sum(dz_w * x_hat, axis=0)
            tl.store(dw_b_ptr + b_idx * stride_dw_b + c_abs, dw_c)
            tl.store(db_b_ptr + b_idx * stride_dw_b + c_abs, db_c)

        n_elems = C_PER_G * HW
        c1 = c1 / n_elems
        c2 = c2 / n_elems

        # Pass 2: compute dx
        for c in range(C_PER_G):
            c_abs = c_start + c
            c_off = c_abs * stride_c
            w = tl.load(w_ptr + c_abs).to(tl.float32)
            bias = tl.load(b_ptr + c_abs).to(tl.float32)
            for hw_start in range(0, HW, BLOCK_HW):
                offs = hw_start + tl.arange(0, BLOCK_HW)
                mask = offs < HW
                val = tl.load(x_b + c_off + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                dy = tl.load(dy_b + c_off + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                x_hat = (val - mean) * rstd
                z = x_hat * w + bias
                sig = tl.sigmoid(z)
                dz = dy * sig * (1.0 + z * (1.0 - sig))
                dx = rstd * (dz * w - c1 - x_hat * c2)
                tl.store(dx_b + c_off + offs, dx, mask=mask)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(x, weight, bias, num_groups: int, eps: float):
    dt = x.dtype
    return F.silu(F.group_norm(x.float(), num_groups, weight.float(), bias.float(), eps=eps)).to(dt)


def _triton_forward(x, weight, bias, num_groups: int, eps: float, save_stats: bool):
    B, C = x.shape[0], x.shape[1]
    HW = x.numel() // (B * C)
    x_3d = x.contiguous().view(B, C, HW)
    y_3d = torch.empty_like(x_3d)
    mean = torch.empty((B * num_groups,), device=x.device, dtype=torch.float32) if save_stats else x_3d
    rstd = torch.empty((B * num_groups,), device=x.device, dtype=torch.float32) if save_stats else x_3d

    _group_norm_silu_fwd_kernel[(B * num_groups,)](
        x_3d, weight.contiguous(), bias.contiguous(), y_3d, mean, rstd,
        HW, num_groups, x_3d.stride(0), x_3d.stride(1), eps,
        C_PER_G=C // num_groups, SAVE_STATS=save_stats,
    )
    return y_3d.view_as(x), (mean if save_stats else None), (rstd if save_stats else None)


def fused_group_norm_silu_inference(x, weight, bias, num_groups: int = 32, eps: float = 1e-6):
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, weight, bias, num_groups, eps)
    y, _, _ = _triton_forward(x, weight, bias, num_groups, eps, save_stats=False)
    return y


class _FusedGroupNormSiLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, num_groups: int, eps: float):
        y, mean, rstd = _triton_forward(x, weight, bias, num_groups, eps, save_stats=True)
        ctx.save_for_backward(x, weight, bias, mean, rstd)
        ctx.num_groups = num_groups
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, bias, mean, rstd = ctx.saved_tensors
        B, C = x.shape[0], x.shape[1]
        HW = x.numel() // (B * C)
        x_3d = x.contiguous().view(B, C, HW)
        dy_3d = dy.contiguous().view(B, C, HW)
        dx_3d = torch.empty_like(x_3d)
        dw_b = torch.empty((B, C), device=x.device, dtype=torch.float32)
        db_b = torch.empty((B, C), device=x.device, dtype=torch.float32)

        _group_norm_silu_bwd_kernel[(B * ctx.num_groups,)](
            dy_3d, x_3d, weight.contiguous(), bias.contiguous(), mean, rstd,
            dx_3d, dw_b, db_b,
            HW, ctx.num_groups, x_3d.stride(0), x_3d.stride(1), dw_b.stride(0),
            C_PER_G=C // ctx.num_groups,
        )
        return dx_3d.view_as(x), dw_b.sum(dim=0).to(weight.dtype), db_b.sum(dim=0).to(bias.dtype), None, None


def fused_group_norm_silu_training(x, weight, bias, num_groups: int = 32, eps: float = 1e-6):
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, weight, bias, num_groups, eps)
    return _FusedGroupNormSiLUFn.apply(x, weight, bias, num_groups, eps)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_group_norm_silu", mutates_args=())
    def _compile_op(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, num_groups: int, eps: float) -> torch.Tensor:
        return fused_group_norm_silu_inference(x, weight, bias, num_groups, eps)

    @_compile_op.register_fake
    def _compile_op_fake(x, weight, bias, num_groups, eps):
        return torch.empty_like(x)


def fused_group_norm_silu_compile(x, weight, bias, num_groups: int = 32, eps: float = 1e-6):
    if hasattr(torch.library, "custom_op"):
        return _compile_op(x, weight, bias, num_groups, eps)
    return fused_group_norm_silu_inference(x, weight, bias, num_groups, eps)


fused_group_norm_silu = fused_group_norm_silu_inference
