"""Fused Triton kernels for MambaRMSNormGated with 3 modes: Inference, Training, and Compile."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"ROWS_PER_BLOCK": 1}, num_warps=2, num_stages=2),
            triton.Config({"ROWS_PER_BLOCK": 4}, num_warps=2, num_stages=2),
            triton.Config({"ROWS_PER_BLOCK": 4}, num_warps=4, num_stages=2),
            triton.Config({"ROWS_PER_BLOCK": 8}, num_warps=2, num_stages=2),
            triton.Config({"ROWS_PER_BLOCK": 8}, num_warps=4, num_stages=3),
            triton.Config({"ROWS_PER_BLOCK": 8}, num_warps=8, num_stages=2),
        ],
        key=["group_size", "HAS_GATE", "SAVE_RSTD"],
    )
    @triton.jit
    def _mamba_rms_norm_gated_fwd_kernel(
        x_ptr,
        w_ptr,
        gate_ptr,
        y_ptr,
        rstd_ptr,
        n_rows,
        stride_x_row,
        stride_y_row,
        stride_gate_row,
        group_size,
        num_groups,
        eps,
        HAS_GATE: tl.constexpr,
        SAVE_RSTD: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
    ):
        row_block_idx = tl.program_id(0)
        group_idx = tl.program_id(1)

        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < group_size
        group_col_start = group_idx * group_size
        w_off = group_col_start + col_offsets

        # Load weight once into registers and reuse across ROWS_PER_BLOCK rows
        w = tl.load(w_ptr + w_off, mask=mask, other=0.0).to(tl.float32)

        row_start = row_block_idx * ROWS_PER_BLOCK
        for r in range(ROWS_PER_BLOCK):
            row_idx = row_start + r
            if row_idx < n_rows:
                x_off = row_idx * stride_x_row + group_col_start + col_offsets
                y_off = row_idx * stride_y_row + group_col_start + col_offsets

                x = tl.load(
                    x_ptr + x_off, mask=mask, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
                if HAS_GATE:
                    g_off = row_idx * stride_gate_row + group_col_start + col_offsets
                    g = tl.load(
                        gate_ptr + g_off, mask=mask, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                    x = x * (g * tl.sigmoid(g))

                mean_sq = tl.sum(x * x, axis=0) / group_size
                rstd = tl.rsqrt(mean_sq + eps)
                if SAVE_RSTD:
                    tl.store(rstd_ptr + row_idx * num_groups + group_idx, rstd)

                y = x * rstd * w
                tl.store(y_ptr + y_off, y, mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({"ROWS_PER_BLOCK": 4}, num_warps=2, num_stages=2),
            triton.Config({"ROWS_PER_BLOCK": 4}, num_warps=4, num_stages=2),
            triton.Config({"ROWS_PER_BLOCK": 8}, num_warps=4, num_stages=2),
            triton.Config({"ROWS_PER_BLOCK": 8}, num_warps=4, num_stages=3),
            triton.Config({"ROWS_PER_BLOCK": 8}, num_warps=8, num_stages=2),
        ],
        key=["group_size", "HAS_GATE"],
        reset_to_zero=["dw_partial_ptr"],
    )
    @triton.jit
    def _mamba_rms_norm_gated_bwd_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        gate_ptr,
        rstd_ptr,
        dx_ptr,
        dgate_ptr,
        dw_partial_ptr,
        n_rows,
        stride_row,
        stride_dw_row,
        group_size,
        num_groups,
        HAS_GATE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
    ):
        row_block_idx = tl.program_id(0)
        group_idx = tl.program_id(1)

        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < group_size
        group_col_start = group_idx * group_size
        w_off = group_col_start + col_offsets

        w = tl.load(w_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

        row_start = row_block_idx * ROWS_PER_BLOCK
        for r in range(ROWS_PER_BLOCK):
            row_idx = row_start + r
            if row_idx < n_rows:
                off = row_idx * stride_row + group_col_start + col_offsets
                dy = tl.load(
                    dy_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
                x = tl.load(
                    x_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
                rstd = tl.load(rstd_ptr + row_idx * num_groups + group_idx)

                if HAS_GATE:
                    g = tl.load(
                        gate_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                    sig_g = tl.sigmoid(g)
                    silu_g = g * sig_g
                    xg = x * silu_g
                else:
                    xg = x

                x_hat = xg * rstd
                dw_acc += dy * x_hat

                dy_w = dy * w
                c = tl.sum(dy_w * x_hat, axis=0) / group_size
                dxg = rstd * (dy_w - x_hat * c)

                if HAS_GATE:
                    dx = dxg * silu_g
                    dsilu_g = sig_g * (1.0 + g * (1.0 - sig_g))
                    dgate = dxg * x * dsilu_g
                    tl.store(dx_ptr + off, dx, mask=mask)
                    tl.store(dgate_ptr + off, dgate, mask=mask)
                else:
                    tl.store(dx_ptr + off, dxg, mask=mask)

        # Write 1 accumulated dw partial per ROWS_PER_BLOCK instead of 1 per row
        dw_out_off = row_block_idx * stride_dw_row + group_col_start + col_offsets
        tl.store(dw_partial_ptr + dw_out_off, dw_acc, mask=mask)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None = None,
    eps: float = 1e-5,
    group_size: int | None = None,
) -> torch.Tensor:
    input_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    if gate is not None:
        x_fp32 = x_fp32 * F.silu(gate.to(torch.float32))
    hidden_size = x_fp32.shape[-1]
    gsize = group_size or hidden_size
    orig_shape = x_fp32.shape
    x_grouped = x_fp32.reshape(*orig_shape[:-1], hidden_size // gsize, gsize)
    var = x_grouped.pow(2).mean(dim=-1, keepdim=True)
    out = (x_grouped * torch.rsqrt(var + eps)).reshape(orig_shape) * weight.to(torch.float32)
    return out.to(input_dtype)


def _triton_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None,
    eps: float,
    gsize: int,
    save_rstd: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    hidden_size = x.shape[-1]
    x_2d = x.contiguous().reshape(-1, hidden_size)
    y_2d = torch.empty_like(x_2d)
    n_rows = x_2d.shape[0]
    num_groups = hidden_size // gsize
    block_size = triton.next_power_of_2(gsize)

    rstd = torch.empty((n_rows, num_groups), device=x.device, dtype=torch.float32) if save_rstd else x_2d

    if gate is not None:
        gate_2d = gate.contiguous().reshape(-1, hidden_size)
        gate_ptr = gate_2d
        stride_gate_row = gate_2d.stride(0)
        has_gate = True
    else:
        gate_ptr = x_2d
        stride_gate_row = 0
        has_gate = False

    grid = lambda meta: (triton.cdiv(n_rows, meta["ROWS_PER_BLOCK"]), num_groups)
    _mamba_rms_norm_gated_fwd_kernel[grid](
        x_2d,
        weight.contiguous(),
        gate_ptr,
        y_2d,
        rstd,
        n_rows,
        x_2d.stride(0),
        y_2d.stride(0),
        stride_gate_row,
        gsize,
        num_groups,
        eps,
        HAS_GATE=has_gate,
        SAVE_RSTD=save_rstd,
        BLOCK_SIZE=block_size,
    )
    return y_2d.reshape(x.shape), (rstd if save_rstd else None)


# ---------------------------------------------------------------------------
# 1. INFERENCE MODE (forward-only, does not write rstd to HBM)
# ---------------------------------------------------------------------------
def mamba_rms_norm_gated_inference(
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None = None,
    eps: float = 1e-5,
    group_size: int | None = None,
) -> torch.Tensor:
    """Inference-only fused grouped gated RMSNorm (no backward state saved)."""
    hidden_size = x.shape[-1]
    gsize = group_size or hidden_size
    if hidden_size % gsize != 0:
        raise ValueError(f"hidden_size ({hidden_size}) must be divisible by group_size ({gsize})")
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, weight, gate=gate, eps=eps, group_size=gsize)
    y, _ = _triton_forward(x, weight, gate, eps, gsize, save_rstd=False)
    return y


# ---------------------------------------------------------------------------
# 2. TRAINING MODE (forward + fused Triton backward via autograd.Function)
# ---------------------------------------------------------------------------
class _MambaRMSNormGatedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, gate, eps: float, gsize: int):
        y, rstd = _triton_forward(x, weight, gate, eps, gsize, save_rstd=True)
        ctx.save_for_backward(x, weight, gate, rstd)
        ctx.gsize = gsize
        ctx.has_gate = gate is not None
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, gate, rstd = ctx.saved_tensors
        gsize = ctx.gsize
        has_gate = ctx.has_gate
        hidden_size = x.shape[-1]

        dy_2d = dy.contiguous().reshape(-1, hidden_size)
        x_2d = x.contiguous().reshape(-1, hidden_size)
        n_rows = x_2d.shape[0]
        num_groups = hidden_size // gsize
        block_size = triton.next_power_of_2(gsize)

        dx_2d = torch.empty_like(x_2d)
        dgate_2d = torch.empty_like(x_2d) if has_gate else dx_2d
        # Max row blocks is ceil(n_rows / min_rows_per_block=4)
        max_row_blocks = (n_rows + 3) // 4
        dw_partial = torch.zeros((max_row_blocks, hidden_size), device=x.device, dtype=torch.float32)
        gate_2d = gate.contiguous().reshape(-1, hidden_size) if has_gate else x_2d

        grid = lambda meta: (triton.cdiv(n_rows, meta["ROWS_PER_BLOCK"]), num_groups)
        _mamba_rms_norm_gated_bwd_kernel[grid](
            dy_2d,
            x_2d,
            weight.contiguous(),
            gate_2d,
            rstd,
            dx_2d,
            dgate_2d,
            dw_partial,
            n_rows,
            x_2d.stride(0),
            dw_partial.stride(0),
            gsize,
            num_groups,
            HAS_GATE=has_gate,
            BLOCK_SIZE=block_size,
        )
        dw = dw_partial.sum(dim=0).to(weight.dtype)
        return dx_2d.reshape(x.shape), dw, (dgate_2d.reshape(x.shape) if has_gate else None), None, None


def mamba_rms_norm_gated_training(
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None = None,
    eps: float = 1e-5,
    group_size: int | None = None,
) -> torch.Tensor:
    """Training-ready fused grouped gated RMSNorm with fused Triton backward."""
    hidden_size = x.shape[-1]
    gsize = group_size or hidden_size
    if hidden_size % gsize != 0:
        raise ValueError(f"hidden_size ({hidden_size}) must be divisible by group_size ({gsize})")
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, weight, gate=gate, eps=eps, group_size=gsize)
    return _MambaRMSNormGatedFn.apply(x, weight, gate, eps, gsize)


# ---------------------------------------------------------------------------
# 3. TORCH.COMPILE MODE (custom_op + fake tensor registration, zero graph breaks)
# ---------------------------------------------------------------------------
if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::mamba_rms_norm_gated", mutates_args=())
    def _compile_op(
        x: torch.Tensor,
        weight: torch.Tensor,
        gate: torch.Tensor | None,
        eps: float,
        gsize: int,
    ) -> torch.Tensor:
        return mamba_rms_norm_gated_inference(x, weight, gate=gate, eps=eps, group_size=gsize)

    @_compile_op.register_fake
    def _compile_op_fake(
        x: torch.Tensor,
        weight: torch.Tensor,
        gate: torch.Tensor | None,
        eps: float,
        gsize: int,
    ) -> torch.Tensor:
        return torch.empty_like(x)


def mamba_rms_norm_gated_compile(
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None = None,
    eps: float = 1e-5,
    group_size: int | None = None,
) -> torch.Tensor:
    """torch.compile-friendly custom_op entry point."""
    hidden_size = x.shape[-1]
    gsize = group_size or hidden_size
    if hasattr(torch.library, "custom_op"):
        return _compile_op(x, weight, gate, eps, gsize)
    return mamba_rms_norm_gated_inference(x, weight, gate=gate, eps=eps, group_size=gsize)


# Default alias & HF kernels nn.Module wrappers for register_kernel_mapping
mamba_rms_norm_gated = mamba_rms_norm_gated_inference


class MambaRMSNormGatedInference(nn.Module):
    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        return mamba_rms_norm_gated_inference(
            hidden_states, self.weight, gate=gate, eps=self.variance_epsilon, group_size=self.group_size
        )


class MambaRMSNormGatedTraining(nn.Module):
    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        return mamba_rms_norm_gated_training(
            hidden_states, self.weight, gate=gate, eps=self.variance_epsilon, group_size=self.group_size
        )


class MambaRMSNormGatedCompile(nn.Module):
    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        return mamba_rms_norm_gated_compile(
            hidden_states, self.weight, gate=gate, eps=self.variance_epsilon, group_size=self.group_size
        )
