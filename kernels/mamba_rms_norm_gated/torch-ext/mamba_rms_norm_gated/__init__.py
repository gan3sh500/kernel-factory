"""Fused Triton kernel for MambaRMSNormGated (grouped gated RMSNorm)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _mamba_rms_norm_gated_kernel(
        x_ptr,
        w_ptr,
        gate_ptr,
        y_ptr,
        stride_x_row,
        stride_y_row,
        stride_gate_row,
        group_size,
        num_groups,
        eps,
        HAS_GATE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        group_idx = tl.program_id(1)

        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < group_size
        group_col_start = group_idx * group_size

        x_off = row_idx * stride_x_row + group_col_start + col_offsets
        w_off = group_col_start + col_offsets
        y_off = row_idx * stride_y_row + group_col_start + col_offsets

        x = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE:
            g_off = row_idx * stride_gate_row + group_col_start + col_offsets
            g = tl.load(gate_ptr + g_off, mask=mask, other=0.0).to(tl.float32)
            # SiLU(g) = g * sigmoid(g)
            x = x * (g * tl.sigmoid(g))

        mean_sq = tl.sum(x * x, axis=0) / group_size
        rstd = tl.rsqrt(mean_sq + eps)
        w = tl.load(w_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
        y = x * rstd * w
        tl.store(y_ptr + y_off, y, mask=mask)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def mamba_rms_norm_gated(
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None = None,
    eps: float = 1e-5,
    group_size: int | None = None,
) -> torch.Tensor:
    """Fused grouped gated RMSNorm (norm_before_gate=False)."""
    hidden_size = x.shape[-1]
    gsize = group_size or hidden_size
    if hidden_size % gsize != 0:
        raise ValueError(f"hidden_size ({hidden_size}) must be divisible by group_size ({gsize})")

    if not HAS_TRITON or not x.is_cuda:
        # Pure PyTorch fallback for CPU / non-Triton environments
        input_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        if gate is not None:
            x_fp32 = x_fp32 * F.silu(gate.to(torch.float32))
        orig_shape = x_fp32.shape
        x_grouped = x_fp32.reshape(*orig_shape[:-1], hidden_size // gsize, gsize)
        var = x_grouped.pow(2).mean(dim=-1, keepdim=True)
        out = (x_grouped * torch.rsqrt(var + eps)).reshape(orig_shape) * weight.to(torch.float32)
        return out.to(input_dtype)

    x_2d = x.contiguous().reshape(-1, hidden_size)
    y_2d = torch.empty_like(x_2d)
    n_rows = x_2d.shape[0]
    num_groups = hidden_size // gsize
    block_size = triton.next_power_of_2(gsize)

    if gate is not None:
        gate_2d = gate.contiguous().reshape(-1, hidden_size)
        gate_ptr = gate_2d
        stride_gate_row = gate_2d.stride(0)
        has_gate = True
    else:
        gate_ptr = x_2d
        stride_gate_row = 0
        has_gate = False

    grid = (n_rows, num_groups)
    _mamba_rms_norm_gated_kernel[grid](
        x_2d,
        weight.contiguous(),
        gate_ptr,
        y_2d,
        x_2d.stride(0),
        y_2d.stride(0),
        stride_gate_row,
        gsize,
        num_groups,
        eps,
        HAS_GATE=has_gate,
        BLOCK_SIZE=block_size,
    )
    return y_2d.reshape(x.shape)
