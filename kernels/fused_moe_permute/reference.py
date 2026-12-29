"""PyTorch reference for Fused MoE Weighted Unpermute (DeepSeek-V3 / Qwen3-MoE / gpt-oss)."""

from __future__ import annotations

import torch


def make_moe_routing(n_tokens: int, top_k: int, n_experts: int, device: str, dtype: torch.dtype):
    """Create realistic MoE routing indices (inv_perm: [N, K]) and normalized topk_weights [N, K]."""
    logits = torch.randn((n_tokens, n_experts), device=device, dtype=torch.float32)
    topk_vals, topk_ids = torch.topk(logits, k=top_k, dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1).to(dtype)
    # Sort flat (N*K,) assignments by expert id
    flat_ids = topk_ids.reshape(-1)
    sorted_pos = torch.argsort(flat_ids, stable=True)
    inv_perm = torch.empty_like(sorted_pos)
    inv_perm[sorted_pos] = torch.arange(n_tokens * top_k, device=device, dtype=sorted_pos.dtype)
    inv_perm = inv_perm.view(n_tokens, top_k).to(torch.int32).contiguous()
    return inv_perm, topk_weights


def reference_forward(
    expert_out: torch.Tensor,
    inv_perm: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Eager PyTorch reference: gather permuted expert outputs [N*K, D] and weight-sum over K -> [N, D]."""
    orig_dtype = expert_out.dtype
    N, K = inv_perm.shape
    D = expert_out.shape[-1]
    gathered = expert_out.index_select(0, inv_perm.reshape(-1).long()).view(N, K, D).float()
    out = (gathered * topk_weights.float().unsqueeze(-1)).sum(dim=1)
    return out.to(orig_dtype)


def get_test_cases() -> list[dict]:
    return [
        {"N": 256, "D": 1024, "K": 6, "E": 64, "dtype": "float32"},
        {"N": 1024, "D": 2048, "K": 6, "E": 128, "dtype": "float16"},
        {"N": 1024, "D": 2048, "K": 6, "E": 128, "dtype": "bfloat16"},
        {"N": 1024, "D": 2880, "K": 4, "E": 32, "dtype": "bfloat16"},
        {"N": 1, "D": 2048, "K": 8, "E": 256, "dtype": "bfloat16"},
    ]
