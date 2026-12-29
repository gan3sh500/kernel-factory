"""PyTorch reference for MambaRMSNormGated (nvidia/Nemotron-Labs-Cascade-3-30B-A3B).

Matches `rmsnorm_fn(x, weight, bias=None, z=gate, eps=eps, group_size=group_size, norm_before_gate=False)`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def reference_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None = None,
    eps: float = 1e-5,
    group_size: int | None = None,
) -> torch.Tensor:
    """Reference grouped gated RMSNorm (norm_before_gate=False)."""
    input_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    if gate is not None:
        x_fp32 = x_fp32 * F.silu(gate.to(torch.float32))

    hidden_size = x_fp32.shape[-1]
    gsize = group_size or hidden_size
    assert hidden_size % gsize == 0, f"hidden_size ({hidden_size}) must be divisible by group_size ({gsize})"

    orig_shape = x_fp32.shape
    x_grouped = x_fp32.reshape(*orig_shape[:-1], hidden_size // gsize, gsize)
    variance = x_grouped.pow(2).mean(dim=-1, keepdim=True)
    x_normed = x_grouped * torch.rsqrt(variance + eps)
    out = x_normed.reshape(orig_shape) * weight.to(torch.float32)
    return out.to(input_dtype)


def get_test_cases() -> list[tuple[tuple[int, ...], int, bool, str]]:
    """Return (shape, group_size, use_gate, dtype_name) test cases."""
    return [
        ((2, 128, 1024), 256, True, "float32"),
        ((2, 128, 1024), 256, False, "float32"),
        ((4, 512, 4096), 512, True, "float16"),
        ((4, 512, 4096), 512, True, "bfloat16"),
        ((1, 1, 4096), 512, True, "bfloat16"),  # decode step (batch=1, seq=1)
    ]
