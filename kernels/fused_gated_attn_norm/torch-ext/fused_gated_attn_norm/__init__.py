"""Fused Triton kernels for Qwen3.5 Gated Attention Output + RMSNorm (Inference, Training, Compile)."""

from __future__ import annotations

import torch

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
        key=["D", "SAVE_RSTD"],
    )
    @triton.jit
    def _fused_gated_attn_norm_fwd_kernel(
        o_ptr,
        gate_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        n_rows,
        stride_row,
        D,
        eps,
        SAVE_RSTD: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
    ):
        row_block = tl.program_id(0)
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < D
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        row_start = row_block * ROWS_PER_BLOCK
        for r in range(ROWS_PER_BLOCK):
            row = row_start + r
            if row < n_rows:
                off = row * stride_row + offs
                o = tl.load(o_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                g = tl.load(gate_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

                rstd = tl.rsqrt(tl.sum(o * o, axis=0) / D + eps)
                if SAVE_RSTD:
                    tl.store(rstd_ptr + row, rstd)

                y = (o * rstd * w) * tl.sigmoid(g)
                tl.store(y_ptr + off, y, mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({"ROWS_PER_BLOCK": 4}, num_warps=4, num_stages=2),
            triton.Config({"ROWS_PER_BLOCK": 4}, num_warps=8, num_stages=2),
            triton.Config({"ROWS_PER_BLOCK": 8}, num_warps=8, num_stages=2),
        ],
        key=["D"],
        reset_to_zero=["dw_partial_ptr"],
    )
    @triton.jit
    def _fused_gated_attn_norm_bwd_kernel(
        dy_ptr,
        o_ptr,
        gate_ptr,
        w_ptr,
        rstd_ptr,
        do_ptr,
        dgate_ptr,
        dw_partial_ptr,
        n_rows,
        stride_row,
        stride_dw_row,
        D,
        BLOCK_SIZE: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
    ):
        row_block = tl.program_id(0)
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < D
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

        row_start = row_block * ROWS_PER_BLOCK
        for r in range(ROWS_PER_BLOCK):
            row = row_start + r
            if row < n_rows:
                off = row * stride_row + offs
                dy = tl.load(dy_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                o = tl.load(o_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                g = tl.load(gate_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                rstd = tl.load(rstd_ptr + row)

                sig_g = tl.sigmoid(g)
                o_hat = o * rstd
                normed = o_hat * w

                # dgate = dy * normed * sig_g * (1 - sig_g)
                dgate = dy * normed * sig_g * (1.0 - sig_g)
                tl.store(dgate_ptr + off, dgate, mask=mask)

                # dnormed = dy * sig_g
                dn = dy * sig_g
                dw_acc += dn * o_hat

                dn_w = dn * w
                c = tl.sum(dn_w * o_hat, axis=0) / D
                do = rstd * (dn_w - o_hat * c)
                tl.store(do_ptr + off, do, mask=mask)

        tl.store(dw_partial_ptr + row_block * stride_dw_row + offs, dw_acc, mask=mask)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(o, gate, weight, eps: float):
    dtype = o.dtype
    of, gf, wf = o.to(torch.float32), gate.to(torch.float32), weight.to(torch.float32)
    rstd = torch.rsqrt(of.pow(2).mean(dim=-1, keepdim=True) + eps)
    return ((of * rstd * wf) * torch.sigmoid(gf)).to(dtype)


def _triton_forward(o, gate, weight, eps: float, save_rstd: bool):
    D = o.shape[-1]
    o_2d = o.contiguous().view(-1, D)
    g_2d = gate.contiguous().view(-1, D)
    y_2d = torch.empty_like(o_2d)
    n_rows = o_2d.shape[0]
    block_size = triton.next_power_of_2(D)
    rstd = torch.empty((n_rows,), device=o.device, dtype=torch.float32) if save_rstd else o_2d

    grid = lambda meta: (triton.cdiv(n_rows, meta["ROWS_PER_BLOCK"]),)
    _fused_gated_attn_norm_fwd_kernel[grid](
        o_2d,
        g_2d,
        weight.contiguous(),
        y_2d,
        rstd,
        n_rows,
        o_2d.stride(0),
        D,
        eps,
        SAVE_RSTD=save_rstd,
        BLOCK_SIZE=block_size,
    )
    return y_2d.view_as(o), (rstd if save_rstd else None)


# 1. INFERENCE MODE
def fused_gated_attn_norm_inference(o, gate, weight, eps: float = 1e-6):
    if not HAS_TRITON or not o.is_cuda:
        return _pytorch_fallback(o, gate, weight, eps)
    y, _ = _triton_forward(o, gate, weight, eps, save_rstd=False)
    return y


# 2. TRAINING MODE
class _FusedGatedAttnNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, o, gate, weight, eps: float):
        y, rstd = _triton_forward(o, gate, weight, eps, save_rstd=True)
        ctx.save_for_backward(o, gate, weight, rstd)
        return y

    @staticmethod
    def backward(ctx, dy):
        o, gate, weight, rstd = ctx.saved_tensors
        D = o.shape[-1]
        dy_2d = dy.contiguous().view(-1, D)
        o_2d = o.contiguous().view(-1, D)
        g_2d = gate.contiguous().view(-1, D)
        n_rows = o_2d.shape[0]
        block_size = triton.next_power_of_2(D)

        do_2d = torch.empty_like(o_2d)
        dg_2d = torch.empty_like(g_2d)
        max_row_blocks = (n_rows + 3) // 4
        dw_partial = torch.zeros((max_row_blocks, D), device=o.device, dtype=torch.float32)

        grid = lambda meta: (triton.cdiv(n_rows, meta["ROWS_PER_BLOCK"]),)
        _fused_gated_attn_norm_bwd_kernel[grid](
            dy_2d,
            o_2d,
            g_2d,
            weight.contiguous(),
            rstd,
            do_2d,
            dg_2d,
            dw_partial,
            n_rows,
            o_2d.stride(0),
            dw_partial.stride(0),
            D,
            BLOCK_SIZE=block_size,
        )
        dw = dw_partial.sum(dim=0).to(weight.dtype)
        return do_2d.view_as(o), dg_2d.view_as(gate), dw, None


def fused_gated_attn_norm_training(o, gate, weight, eps: float = 1e-6):
    if not HAS_TRITON or not o.is_cuda:
        return _pytorch_fallback(o, gate, weight, eps)
    return _FusedGatedAttnNormFn.apply(o, gate, weight, eps)


# 3. COMPILE MODE
if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_gated_attn_norm", mutates_args=())
    def _compile_op(o: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        return fused_gated_attn_norm_inference(o, gate, weight, eps)

    @_compile_op.register_fake
    def _compile_op_fake(o, gate, weight, eps):
        return torch.empty_like(o)


def fused_gated_attn_norm_compile(o, gate, weight, eps: float = 1e-6):
    if hasattr(torch.library, "custom_op"):
        return _compile_op(o, gate, weight, eps)
    return fused_gated_attn_norm_inference(o, gate, weight, eps)


fused_gated_attn_norm = fused_gated_attn_norm_inference
