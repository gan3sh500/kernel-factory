"""PyTorch reference for Fused MoE Grouped-GEMM (DeepSeek-V3 / Qwen3-MoE / gpt-oss / Inkling / Ergo)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def make_grouped_inputs(
    total_tokens: int,
    num_experts: int,
    k_dim: int,
    n_dim: int,
    device: str,
    dtype: torch.dtype,
):
    """Create permuted tokens [M, K], expert weights [E, N, K], and expert_offsets [E+1]."""
    x = torch.randn((total_tokens, k_dim), device=device, dtype=dtype) * 0.1
    w = torch.randn((num_experts, n_dim, k_dim), device=device, dtype=dtype) * (k_dim ** -0.5)
    # Balanced-ish random assignment across experts
    counts = torch.full((num_experts,), total_tokens // num_experts, device=device, dtype=torch.int32)
    counts[: total_tokens % num_experts] += 1
    offsets = torch.zeros((num_experts + 1,), device=device, dtype=torch.int32)
    offsets[1:] = torch.cumsum(counts, dim=0)
    return x, w, offsets


def reference_forward(
    x: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Eager PyTorch reference: Python loop over experts (what transformers/TRL does)."""
    M = x.shape[0]
    E, N, _ = w.shape
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    offsets_list = offsets.tolist()
    for e in range(E):
        s, t = offsets_list[e], offsets_list[e + 1]
        if t > s:
            out[s:t] = F.linear(x[s:t], w[e])
    return out


def get_test_cases() -> list[dict]:
    return [
        {"M": 512, "E": 16, "K": 256, "N": 256, "dtype": "float32"},
        {"M": 2048, "E": 32, "K": 512, "N": 512, "dtype": "float16"},
        {"M": 2048, "E": 32, "K": 512, "N": 512, "dtype": "bfloat16"},
        {"M": 4096, "E": 64, "K": 1024, "N": 512, "dtype": "bfloat16"},
    ]
