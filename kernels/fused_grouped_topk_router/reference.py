"""PyTorch reference for NemotronHTopkRouter / DeepSeek-V3 grouped sigmoid top-k routing."""

from __future__ import annotations

import torch


def reference_forward(
    router_logits: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int = 6,
    n_group: int = 8,
    topk_group: int = 4,
    routed_scaling_factor: float = 2.5,
    norm_topk_prob: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference grouped sigmoid top-k MoE router (Nemotron-3 / DeepSeek-V3)."""
    n_tokens, n_routed_experts = router_logits.shape
    scores = router_logits.to(torch.float32).sigmoid()

    with torch.no_grad():
        scores_for_choice = scores.view(-1, n_routed_experts) + e_score_correction_bias.to(torch.float32).unsqueeze(0)
        group_scores = (
            scores_for_choice.view(-1, n_group, n_routed_experts // n_group)
            .topk(2, dim=-1)[0]
            .sum(dim=-1)
        )
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, n_group, n_routed_experts // n_group)
            .reshape(-1, n_routed_experts)
        )
        scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), 0.0)
        topk_indices = torch.topk(scores_for_choice, k=top_k, dim=-1, sorted=True)[1]

    topk_weights = scores.gather(1, topk_indices)
    if norm_topk_prob:
        denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
        topk_weights = topk_weights / denominator
    topk_weights = topk_weights * routed_scaling_factor
    return topk_indices, topk_weights


def get_test_cases() -> list[dict]:
    """Return realistic Nemotron-3 / DeepSeek-V3 MoE router test cases."""
    return [
        {"n_tokens": 256, "n_experts": 128, "n_group": 8, "topk_group": 4, "top_k": 6, "dtype": "float32"},
        {"n_tokens": 2048, "n_experts": 128, "n_group": 8, "topk_group": 4, "top_k": 6, "dtype": "float16"},
        {"n_tokens": 2048, "n_experts": 128, "n_group": 8, "topk_group": 4, "top_k": 6, "dtype": "bfloat16"},
        {"n_tokens": 2048, "n_experts": 256, "n_group": 8, "topk_group": 4, "top_k": 8, "dtype": "bfloat16"},
        {"n_tokens": 1, "n_experts": 128, "n_group": 8, "topk_group": 4, "top_k": 6, "dtype": "bfloat16"},
    ]
