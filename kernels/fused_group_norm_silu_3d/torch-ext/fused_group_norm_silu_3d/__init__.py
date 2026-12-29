"""Fused Triton kernels for 3D Spatial-Temporal GroupNorm + SiLU (Wan2.1/2.2 / LTX-2.5 Video VAEs) - 3 Modes."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_THW": 512}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_THW": 512}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_THW": 1024}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_THW": 2048}, num_warps=8, num_stages=2),
        ],
        key=["C_PER_G", "THW", "SAVE_STATS"],
    )
    @triton.jit
    def _gn3d_silu_fwd_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        y_ptr,
        mean_ptr,
        rstd_ptr,
        THW,
        G,
        stride_b,
        stride_c,
        eps,
        C_PER_G: tl.constexpr,
        SAVE_STATS: tl.constexpr,
        BLOCK_THW: tl.constexpr,
    ):
        bg = tl.program_id(0)
        b_idx = bg // G
        g_idx = bg % G
        c_start = g_idx * C_PER_G
        x_b = x_ptr + b_idx * stride_b
        y_b = y_ptr + b_idx * stride_b

        sum_x = tl.zeros((), dtype=tl.float32)
        sum_x2 = tl.zeros((), dtype=tl.float32)
        for c in range(C_PER_G):
            c_off = (c_start + c) * stride_c
            for thw_start in range(0, THW, BLOCK_THW):
                offs = thw_start + tl.arange(0, BLOCK_THW)
                mask = offs < THW
                val = tl.load(x_b + c_off + offs, mask=mask, other=0.0).to(tl.float32)
                sum_x += tl.sum(val, axis=0)
                sum_x2 += tl.sum(val * val, axis=0)

        n_elems = C_PER_G * THW
        mean = sum_x / n_elems
        var = tl.maximum(sum_x2 / n_elems - mean * mean, 0.0)
        rstd = tl.rsqrt(var + eps)
        if SAVE_STATS:
            tl.store(mean_ptr + bg, mean)
            tl.store(rstd_ptr + bg, rstd)

        for c in range(C_PER_G):
            c_abs = c_start + c
            c_off = c_abs * stride_c
            w = tl.load(w_ptr + c_abs).to(tl.float32)
            bias = tl.load(b_ptr + c_abs).to(tl.float32)
            for thw_start in range(0, THW, BLOCK_THW):
                offs = thw_start + tl.arange(0, BLOCK_THW)
                mask = offs < THW
                val = tl.load(
                    x_b + c_off + offs,
                    mask=mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                z = (val - mean) * rstd * w + bias
                y = z * tl.sigmoid(z)
                tl.store(y_b + c_off + offs, y, mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_THW": 512}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_THW": 1024}, num_warps=8, num_stages=1),
            triton.Config({"BLOCK_THW": 2048}, num_warps=8, num_stages=1),
        ],
        key=["C_PER_G", "THW"],
    )
    @triton.jit
    def _gn3d_silu_bwd_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        b_ptr,
        mean_ptr,
        rstd_ptr,
        dx_ptr,
        dw_b_ptr,
        db_b_ptr,
        THW,
        G,
        stride_b,
        stride_c,
        stride_dw_b,
        C_PER_G: tl.constexpr,
        BLOCK_THW: tl.constexpr,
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

        c1 = tl.zeros((), dtype=tl.float32)
        c2 = tl.zeros((), dtype=tl.float32)
        for c in range(C_PER_G):
            c_abs = c_start + c
            c_off = c_abs * stride_c
            w = tl.load(w_ptr + c_abs).to(tl.float32)
            bias = tl.load(b_ptr + c_abs).to(tl.float32)
            dw_c = tl.zeros((), dtype=tl.float32)
            db_c = tl.zeros((), dtype=tl.float32)
            for thw_start in range(0, THW, BLOCK_THW):
                offs = thw_start + tl.arange(0, BLOCK_THW)
                mask = offs < THW
                val = tl.load(x_b + c_off + offs, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(dy_b + c_off + offs, mask=mask, other=0.0).to(tl.float32)
                xhat = (val - mean) * rstd
                z = xhat * w + bias
                sig = tl.sigmoid(z)
                dz = tl.where(mask, dy * sig * (1.0 + z * (1.0 - sig)), 0.0)
                dw_c += tl.sum(dz * xhat, axis=0)
                db_c += tl.sum(dz, axis=0)
                dz_w = dz * w
                c1 += tl.sum(dz_w, axis=0)
                c2 += tl.sum(dz_w * xhat, axis=0)
            tl.store(dw_b_ptr + b_idx * stride_dw_b + c_abs, dw_c)
            tl.store(db_b_ptr + b_idx * stride_dw_b + c_abs, db_c)

        inv_n = 1.0 / (C_PER_G * THW)
        c1 = c1 * inv_n
        c2 = c2 * inv_n

        for c in range(C_PER_G):
            c_abs = c_start + c
            c_off = c_abs * stride_c
            w = tl.load(w_ptr + c_abs).to(tl.float32)
            bias = tl.load(b_ptr + c_abs).to(tl.float32)
            for thw_start in range(0, THW, BLOCK_THW):
                offs = thw_start + tl.arange(0, BLOCK_THW)
                mask = offs < THW
                val = tl.load(
                    x_b + c_off + offs,
                    mask=mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                dy = tl.load(
                    dy_b + c_off + offs,
                    mask=mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                xhat = (val - mean) * rstd
                z = xhat * w + bias
                sig = tl.sigmoid(z)
                dz = dy * sig * (1.0 + z * (1.0 - sig))
                dx = (dz * w - c1 - xhat * c2) * rstd
                tl.store(dx_b + c_off + offs, dx, mask=mask)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(x, weight, bias, num_groups: int = 32, eps: float = 1e-6):
    orig_dtype = x.dtype
    return F.silu(F.group_norm(x.float(), num_groups, weight.float(), bias.float(), eps)).to(orig_dtype)


def fused_group_norm_silu_3d_inference(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, weight, bias, num_groups, eps)
    x_c = x.contiguous()
    B, C, T, H, W = x_c.shape
    THW = T * H * W
    c_per_g = C // num_groups
    y = torch.empty_like(x_c)
    dummy = torch.empty(1, device=x_c.device, dtype=torch.float32)
    _gn3d_silu_fwd_kernel[(B * num_groups,)](
        x_c,
        weight.contiguous(),
        bias.contiguous(),
        y,
        dummy,
        dummy,
        THW,
        num_groups,
        C * THW,
        THW,
        eps,
        C_PER_G=c_per_g,
        SAVE_STATS=False,
    )
    return y


class _FusedGroupNormSiLU3DFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, num_groups: int, eps: float):
        x_c = x.contiguous()
        w_c = weight.contiguous()
        b_c = bias.contiguous()
        B, C, T, H, W = x_c.shape
        THW = T * H * W
        c_per_g = C // num_groups
        y = torch.empty_like(x_c)
        mean = torch.empty((B * num_groups,), device=x_c.device, dtype=torch.float32)
        rstd = torch.empty((B * num_groups,), device=x_c.device, dtype=torch.float32)
        _gn3d_silu_fwd_kernel[(B * num_groups,)](
            x_c,
            w_c,
            b_c,
            y,
            mean,
            rstd,
            THW,
            num_groups,
            C * THW,
            THW,
            eps,
            C_PER_G=c_per_g,
            SAVE_STATS=True,
        )
        ctx.save_for_backward(x_c, w_c, b_c, mean, rstd)
        ctx.num_groups = num_groups
        return y

    @staticmethod
    def backward(ctx, dy):
        x_c, w_c, b_c, mean, rstd = ctx.saved_tensors
        dy_c = dy.contiguous()
        B, C, T, H, W = x_c.shape
        THW = T * H * W
        num_groups = ctx.num_groups
        c_per_g = C // num_groups
        dx = torch.empty_like(x_c)
        dw_b = torch.empty((B, C), device=x_c.device, dtype=torch.float32)
        db_b = torch.empty((B, C), device=x_c.device, dtype=torch.float32)
        _gn3d_silu_bwd_kernel[(B * num_groups,)](
            dy_c,
            x_c,
            w_c,
            b_c,
            mean,
            rstd,
            dx,
            dw_b,
            db_b,
            THW,
            num_groups,
            C * THW,
            THW,
            C,
            C_PER_G=c_per_g,
        )
        return dx, dw_b.sum(dim=0).to(w_c.dtype), db_b.sum(dim=0).to(b_c.dtype), None, None


def fused_group_norm_silu_3d_training(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, weight, bias, num_groups, eps)
    return _FusedGroupNormSiLU3DFn.apply(x, weight, bias, num_groups, eps)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_group_norm_silu_3d", mutates_args=())
    def _compile_op(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        num_groups: int,
        eps: float,
    ) -> torch.Tensor:
        return fused_group_norm_silu_3d_inference(x, weight, bias, num_groups, eps)

    @_compile_op.register_fake
    def _compile_op_fake(x, weight, bias, num_groups, eps):
        return torch.empty_like(x)


def fused_group_norm_silu_3d_compile(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    if hasattr(torch.library, "custom_op"):
        return _compile_op(x, weight, bias, num_groups, eps)
    return fused_group_norm_silu_3d_inference(x, weight, bias, num_groups, eps)


fused_group_norm_silu_3d = fused_group_norm_silu_3d_inference
