"""Fused Triton Amazon-FMR/Ergo Gated FP32 Residual + RMSNorm - 3 Modes."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"ROWS_PER_BLOCK": 1}, num_warps=4, num_stages=1),
            triton.Config({"ROWS_PER_BLOCK": 2}, num_warps=4, num_stages=2),
            triton.Config({"ROWS_PER_BLOCK": 4}, num_warps=4, num_stages=2),
            triton.Config({"ROWS_PER_BLOCK": 4}, num_warps=8, num_stages=2),
        ],
        key=["D", "SAVE_RSTD"],
    )
    @triton.jit
    def _ergo_gated_res_fwd_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        g_ptr,
        y_ptr,
        rstd_ptr,
        n_rows,
        D,
        stride_x,
        stride_res,
        stride_y,
        eps,
        BLOCK_D: tl.constexpr,
        SAVE_RSTD: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        w = tl.load(w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        g_sig = tl.sigmoid(tl.load(g_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32))
        wg = w * g_sig

        row_start = pid * ROWS_PER_BLOCK
        for r in range(ROWS_PER_BLOCK):
            row = row_start + r
            if row < n_rows:
                x = tl.load(
                    x_ptr + row * stride_x + offs_d,
                    mask=mask_d,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                res = tl.load(
                    res_ptr + row * stride_res + offs_d,
                    mask=mask_d,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
                if SAVE_RSTD:
                    tl.store(rstd_ptr + row, rstd)
                y = res + x * rstd * wg
                tl.store(y_ptr + row * stride_y + offs_d, y, mask=mask_d)

    @triton.autotune(
        configs=[
            triton.Config({"ROWS_PER_BLOCK": 4}, num_warps=4, num_stages=1),
            triton.Config({"ROWS_PER_BLOCK": 8}, num_warps=4, num_stages=1),
            triton.Config({"ROWS_PER_BLOCK": 8}, num_warps=8, num_stages=2),
        ],
        key=["D"],
        reset_to_zero=["dw_partial_ptr", "dg_partial_ptr"],
    )
    @triton.jit
    def _ergo_gated_res_bwd_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        g_ptr,
        rstd_ptr,
        dx_ptr,
        dw_partial_ptr,
        dg_partial_ptr,
        n_rows,
        D,
        stride_dy,
        stride_x,
        stride_dx,
        stride_p,
        BLOCK_D: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        w = tl.load(w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        g_sig = tl.sigmoid(tl.load(g_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32))
        wg = w * g_sig
        dg_factor = w * g_sig * (1.0 - g_sig)

        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        dg_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        row_start = pid * ROWS_PER_BLOCK
        for r in range(ROWS_PER_BLOCK):
            row = row_start + r
            if row < n_rows:
                x = tl.load(
                    x_ptr + row * stride_x + offs_d,
                    mask=mask_d,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                dy = tl.load(
                    dy_ptr + row * stride_dy + offs_d,
                    mask=mask_d,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                rstd = tl.load(rstd_ptr + row)
                xhat = x * rstd

                dw_acc += dy * xhat * g_sig
                dg_acc += dy * xhat * dg_factor

                u = dy * wg
                c = tl.sum(u * xhat, axis=0) / D
                dx = (u - xhat * c) * rstd
                tl.store(dx_ptr + row * stride_dx + offs_d, dx, mask=mask_d)

        tl.store(dw_partial_ptr + pid * stride_p + offs_d, dw_acc, mask=mask_d)
        tl.store(dg_partial_ptr + pid * stride_p + offs_d, dg_acc, mask=mask_d)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(x, residual_fp32, weight, gate, eps: float = 1e-6):
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return residual_fp32.float() + torch.sigmoid(gate.float()) * (xf * rstd * weight.float())


def fused_ergo_gated_residual_inference(
    x: torch.Tensor,
    residual_fp32: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, residual_fp32, weight, gate, eps)
    x_c, res_c, w_c, g_c = x.contiguous(), residual_fp32.contiguous(), weight.contiguous(), gate.contiguous()
    orig_shape = x_c.shape
    D = orig_shape[-1]
    x_2d = x_c.view(-1, D)
    res_2d = res_c.view(-1, D)
    n_rows = x_2d.shape[0]
    y = torch.empty((n_rows, D), device=x_c.device, dtype=torch.float32)
    dummy = torch.empty(1, device=x_c.device, dtype=torch.float32)
    block_d = triton.next_power_of_2(D)
    _ergo_gated_res_fwd_kernel[lambda meta: (triton.cdiv(n_rows, meta["ROWS_PER_BLOCK"]),)](
        x_2d, res_2d, w_c, g_c, y, dummy, n_rows, D, x_2d.stride(0), res_2d.stride(0), y.stride(0), eps, BLOCK_D=block_d, SAVE_RSTD=False
    )
    return y.view(orig_shape)


class _FusedErgoGatedResFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual_fp32, weight, gate, eps: float):
        x_c, res_c, w_c, g_c = x.contiguous(), residual_fp32.contiguous(), weight.contiguous(), gate.contiguous()
        orig_shape = x_c.shape
        D = orig_shape[-1]
        x_2d = x_c.view(-1, D)
        res_2d = res_c.view(-1, D)
        n_rows = x_2d.shape[0]
        y = torch.empty((n_rows, D), device=x_c.device, dtype=torch.float32)
        rstd = torch.empty((n_rows,), device=x_c.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(D)
        _ergo_gated_res_fwd_kernel[lambda meta: (triton.cdiv(n_rows, meta["ROWS_PER_BLOCK"]),)](
            x_2d, res_2d, w_c, g_c, y, rstd, n_rows, D, x_2d.stride(0), res_2d.stride(0), y.stride(0), eps, BLOCK_D=block_d, SAVE_RSTD=True
        )
        ctx.save_for_backward(x_2d, w_c, g_c, rstd)
        ctx.orig_shape = orig_shape
        ctx.res_dtype = residual_fp32.dtype
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy):
        x_2d, w_c, g_c, rstd = ctx.saved_tensors
        dy_c = dy.contiguous()
        dy_2d = dy_c.view(-1, x_2d.shape[-1])
        n_rows, D = x_2d.shape
        dx = torch.empty_like(x_2d)
        max_blocks = triton.cdiv(n_rows, 4)
        dw_partial = torch.zeros((max_blocks, D), device=x_2d.device, dtype=torch.float32)
        dg_partial = torch.zeros((max_blocks, D), device=x_2d.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(D)
        _ergo_gated_res_bwd_kernel[lambda meta: (triton.cdiv(n_rows, meta["ROWS_PER_BLOCK"]),)](
            dy_2d,
            x_2d,
            w_c,
            g_c,
            rstd,
            dx,
            dw_partial,
            dg_partial,
            n_rows,
            D,
            dy_2d.stride(0),
            x_2d.stride(0),
            dx.stride(0),
            dw_partial.stride(0),
            BLOCK_D=block_d,
        )
        dw = dw_partial.sum(dim=0).to(w_c.dtype)
        dg = dg_partial.sum(dim=0).to(g_c.dtype)
        dres = dy_c.to(ctx.res_dtype)
        return dx.view(ctx.orig_shape), dres, dw, dg, None


def fused_ergo_gated_residual_training(x, residual_fp32, weight, gate, eps: float = 1e-6):
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, residual_fp32, weight, gate, eps)
    return _FusedErgoGatedResFn.apply(x, residual_fp32, weight, gate, eps)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_ergo_gated_residual", mutates_args=())
    def _compile_op(
        x: torch.Tensor,
        residual_fp32: torch.Tensor,
        weight: torch.Tensor,
        gate: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        return fused_ergo_gated_residual_inference(x, residual_fp32, weight, gate, eps)

    @_compile_op.register_fake
    def _compile_op_fake(x, residual_fp32, weight, gate, eps):
        return torch.empty(x.shape, device=x.device, dtype=torch.float32)


def fused_ergo_gated_residual_compile(x, residual_fp32, weight, gate, eps: float = 1e-6):
    if hasattr(torch.library, "custom_op"):
        return _compile_op(x, residual_fp32, weight, gate, eps)
    return fused_ergo_gated_residual_inference(x, residual_fp32, weight, gate, eps)


fused_ergo_gated_residual = fused_ergo_gated_residual_inference
