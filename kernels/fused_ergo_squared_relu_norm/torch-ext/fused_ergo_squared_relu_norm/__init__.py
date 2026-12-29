"""Fused Triton Amazon-FMR/Ergo Squared-ReLU + RMSNorm - 3 Modes."""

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
    def _ergo_sq_relu_norm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        n_rows,
        D,
        stride_x,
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
                a = tl.maximum(x, 0.0)
                sq = a * a
                mean_sq2 = tl.sum(sq * sq, axis=0) / D
                rstd = tl.rsqrt(mean_sq2 + eps)
                if SAVE_RSTD:
                    tl.store(rstd_ptr + row, rstd)
                y = sq * rstd * w
                tl.store(y_ptr + row * stride_y + offs_d, y, mask=mask_d)

    @triton.autotune(
        configs=[
            triton.Config({"ROWS_PER_BLOCK": 4}, num_warps=4, num_stages=1),
            triton.Config({"ROWS_PER_BLOCK": 8}, num_warps=4, num_stages=1),
            triton.Config({"ROWS_PER_BLOCK": 8}, num_warps=8, num_stages=2),
        ],
        key=["D"],
        reset_to_zero=["dw_partial_ptr"],
    )
    @triton.jit
    def _ergo_sq_relu_norm_bwd_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        dw_partial_ptr,
        n_rows,
        D,
        stride_dy,
        stride_x,
        stride_dx,
        stride_dwp,
        BLOCK_D: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        w = tl.load(w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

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

                a = tl.maximum(x, 0.0)
                sq = a * a
                sq_hat = sq * rstd
                dw_acc += dy * sq_hat

                g = dy * w
                c = tl.sum(g * sq_hat, axis=0) / D
                dsq = (g - sq_hat * c) * rstd
                # d(ReLU(x)^2)/dx = 2 * ReLU(x)
                dx = dsq * (2.0 * a)
                tl.store(dx_ptr + row * stride_dx + offs_d, dx, mask=mask_d)

        tl.store(dw_partial_ptr + pid * stride_dwp + offs_d, dw_acc, mask=mask_d)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_dtype = x.dtype
    a = torch.relu(x.float())
    sq = a * a
    rstd = torch.rsqrt(sq.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (sq * rstd * weight.float()).to(orig_dtype)


def fused_ergo_squared_relu_norm_inference(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, weight, eps)
    x_c, w_c = x.contiguous(), weight.contiguous()
    orig_shape = x_c.shape
    D = orig_shape[-1]
    x_2d = x_c.view(-1, D)
    n_rows = x_2d.shape[0]
    y = torch.empty_like(x_2d)
    dummy = torch.empty(1, device=x_c.device, dtype=torch.float32)
    block_d = triton.next_power_of_2(D)
    _ergo_sq_relu_norm_fwd_kernel[lambda meta: (triton.cdiv(n_rows, meta["ROWS_PER_BLOCK"]),)](
        x_2d, w_c, y, dummy, n_rows, D, x_2d.stride(0), y.stride(0), eps, BLOCK_D=block_d, SAVE_RSTD=False
    )
    return y.view(orig_shape)


class _FusedErgoSqReLUNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        x_c, w_c = x.contiguous(), weight.contiguous()
        orig_shape = x_c.shape
        D = orig_shape[-1]
        x_2d = x_c.view(-1, D)
        n_rows = x_2d.shape[0]
        y = torch.empty_like(x_2d)
        rstd = torch.empty((n_rows,), device=x_c.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(D)
        _ergo_sq_relu_norm_fwd_kernel[lambda meta: (triton.cdiv(n_rows, meta["ROWS_PER_BLOCK"]),)](
            x_2d, w_c, y, rstd, n_rows, D, x_2d.stride(0), y.stride(0), eps, BLOCK_D=block_d, SAVE_RSTD=True
        )
        ctx.save_for_backward(x_2d, w_c, rstd)
        ctx.orig_shape = orig_shape
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, w_c, rstd = ctx.saved_tensors
        dy_2d = dy.contiguous().view(-1, x_2d.shape[-1])
        n_rows, D = x_2d.shape
        dx = torch.empty_like(x_2d)
        max_blocks = triton.cdiv(n_rows, 4)
        dw_partial = torch.zeros((max_blocks, D), device=x_2d.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(D)
        _ergo_sq_relu_norm_bwd_kernel[lambda meta: (triton.cdiv(n_rows, meta["ROWS_PER_BLOCK"]),)](
            dy_2d,
            x_2d,
            w_c,
            rstd,
            dx,
            dw_partial,
            n_rows,
            D,
            dy_2d.stride(0),
            x_2d.stride(0),
            dx.stride(0),
            dw_partial.stride(0),
            BLOCK_D=block_d,
        )
        dw = dw_partial.sum(dim=0).to(w_c.dtype)
        return dx.view(ctx.orig_shape), dw, None


def fused_ergo_squared_relu_norm_training(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, weight, eps)
    return _FusedErgoSqReLUNormFn.apply(x, weight, eps)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_ergo_squared_relu_norm", mutates_args=())
    def _compile_op(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        return fused_ergo_squared_relu_norm_inference(x, weight, eps)

    @_compile_op.register_fake
    def _compile_op_fake(x, weight, eps):
        return torch.empty_like(x)


def fused_ergo_squared_relu_norm_compile(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if hasattr(torch.library, "custom_op"):
        return _compile_op(x, weight, eps)
    return fused_ergo_squared_relu_norm_inference(x, weight, eps)


fused_ergo_squared_relu_norm = fused_ergo_squared_relu_norm_inference
