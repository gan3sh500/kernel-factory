"""Fused Triton kernels for Grouped Sigmoid Top-K MoE Router (Inference, Training, Compile)."""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=1, num_stages=2),
            triton.Config({}, num_warps=2, num_stages=2),
            triton.Config({}, num_warps=4, num_stages=2),
        ],
        key=["N_EXPERTS", "N_GROUP", "TOPK_GROUP", "TOP_K", "NORM_TOPK_PROB"],
    )
    @triton.jit
    def _fused_grouped_topk_fwd_kernel(
        logits_ptr,
        bias_ptr,
        indices_ptr,
        weights_ptr,
        stride_logits_row,
        stride_idx_row,
        stride_w_row,
        scaling_factor,
        N_EXPERTS: tl.constexpr,
        N_GROUP: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        TOPK_GROUP: tl.constexpr,
        TOP_K: tl.constexpr,
        NORM_TOPK_PROB: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, N_EXPERTS)

        logits = tl.load(
            logits_ptr + row * stride_logits_row + offs, eviction_policy="evict_first"
        ).to(tl.float32)
        bias = tl.load(bias_ptr + offs).to(tl.float32)

        scores = tl.sigmoid(logits)
        biased = scores + bias

        # Reshape to (N_GROUP, GROUP_SIZE) and compute top-2 sum per group
        g_vals = tl.reshape(biased, (N_GROUP, GROUP_SIZE))
        g_col = tl.arange(0, GROUP_SIZE)[None, :]

        max1 = tl.max(g_vals, axis=1)
        idx1 = tl.argmax(g_vals, axis=1)
        g_vals_no_max1 = tl.where(g_col == idx1[:, None], -1.0e30, g_vals)
        max2 = tl.max(g_vals_no_max1, axis=1)
        group_scores = max1 + max2

        # Select top TOPK_GROUP groups
        g_ids = tl.arange(0, N_GROUP)
        group_mask = tl.zeros((N_GROUP,), dtype=tl.int32)
        g_work = group_scores
        for _ in tl.static_range(TOPK_GROUP):
            best_g = tl.argmax(g_work, axis=0)
            group_mask = tl.where(g_ids == best_g, 1, group_mask)
            g_work = tl.where(g_ids == best_g, -1.0e30, g_work)

        # Broadcast group mask back to (N_EXPERTS,)
        full_mask = tl.reshape(
            tl.broadcast_to(group_mask[:, None], (N_GROUP, GROUP_SIZE)), (N_EXPERTS,)
        )
        choice = tl.where(full_mask == 1, biased, 0.0)

        # Select TOP_K experts and gather their un-biased sigmoid scores
        denom = tl.zeros((), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            best_e = tl.argmax(choice, axis=0)
            w_k = tl.sum(tl.where(offs == best_e, scores, 0.0), axis=0)
            tl.store(indices_ptr + row * stride_idx_row + k, best_e.to(tl.int64))
            tl.store(weights_ptr + row * stride_w_row + k, w_k)
            denom += w_k
            choice = tl.where(offs == best_e, -1.0e30, choice)

        # Normalize and scale
        inv_denom = (1.0 / (denom + 1.0e-20)) if NORM_TOPK_PROB else 1.0
        scale = scaling_factor * inv_denom
        for k in tl.static_range(TOP_K):
            w_k = tl.load(weights_ptr + row * stride_w_row + k)
            tl.store(weights_ptr + row * stride_w_row + k, w_k * scale)

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=1, num_stages=2),
            triton.Config({}, num_warps=2, num_stages=2),
            triton.Config({}, num_warps=4, num_stages=2),
        ],
        key=["TOP_K", "NORM_TOPK_PROB"],
    )
    @triton.jit
    def _fused_grouped_topk_bwd_kernel(
        dweights_ptr,
        logits_ptr,
        indices_ptr,
        dlogits_ptr,
        stride_dw_row,
        stride_logits_row,
        stride_idx_row,
        stride_dl_row,
        scaling_factor,
        TOP_K: tl.constexpr,
        NORM_TOPK_PROB: tl.constexpr,
    ):
        row = tl.program_id(0)

        # First pass over TOP_K selected experts: compute denom and dot(dw, s)
        denom = tl.zeros((), dtype=tl.float32)
        dot_dw_s = tl.zeros((), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            idx = tl.load(indices_ptr + row * stride_idx_row + k)
            logit = tl.load(logits_ptr + row * stride_logits_row + idx).to(tl.float32)
            s = tl.sigmoid(logit)
            dw = tl.load(dweights_ptr + row * stride_dw_row + k).to(tl.float32)
            denom += s
            dot_dw_s += dw * s

        inv_denom = 1.0 / (denom + 1.0e-20)
        mean_term = dot_dw_s * inv_denom

        # Second pass: compute dlogit_k and scatter into dlogits
        for k in tl.static_range(TOP_K):
            idx = tl.load(indices_ptr + row * stride_idx_row + k)
            logit = tl.load(logits_ptr + row * stride_logits_row + idx).to(tl.float32)
            s = tl.sigmoid(logit)
            dw = tl.load(dweights_ptr + row * stride_dw_row + k).to(tl.float32)
            if NORM_TOPK_PROB:
                ds = scaling_factor * inv_denom * (dw - mean_term)
            else:
                ds = scaling_factor * dw
            dlogit = ds * s * (1.0 - s)
            tl.store(dlogits_ptr + row * stride_dl_row + idx, dlogit)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(
    router_logits: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_routed_experts = router_logits.shape[-1]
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
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    topk_weights = topk_weights * routed_scaling_factor
    return topk_indices, topk_weights


def _triton_forward(
    router_logits: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits_2d = router_logits.contiguous().view(-1, router_logits.shape[-1])
    n_tokens, n_experts = logits_2d.shape
    group_size = n_experts // n_group

    topk_indices = torch.empty((n_tokens, top_k), device=router_logits.device, dtype=torch.int64)
    topk_weights = torch.empty((n_tokens, top_k), device=router_logits.device, dtype=torch.float32)

    grid = (n_tokens,)
    _fused_grouped_topk_fwd_kernel[grid](
        logits_2d,
        e_score_correction_bias.contiguous(),
        topk_indices,
        topk_weights,
        logits_2d.stride(0),
        topk_indices.stride(0),
        topk_weights.stride(0),
        routed_scaling_factor,
        N_EXPERTS=n_experts,
        N_GROUP=n_group,
        GROUP_SIZE=group_size,
        TOPK_GROUP=topk_group,
        TOP_K=top_k,
        NORM_TOPK_PROB=norm_topk_prob,
    )
    return topk_indices, topk_weights


# ---------------------------------------------------------------------------
# 1. INFERENCE MODE
# ---------------------------------------------------------------------------
def fused_grouped_topk_router_inference(
    router_logits: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int = 6,
    n_group: int = 8,
    topk_group: int = 4,
    routed_scaling_factor: float = 2.5,
    norm_topk_prob: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not HAS_TRITON or not router_logits.is_cuda:
        return _pytorch_fallback(
            router_logits, e_score_correction_bias, top_k, n_group, topk_group, routed_scaling_factor, norm_topk_prob
        )
    return _triton_forward(
        router_logits, e_score_correction_bias, top_k, n_group, topk_group, routed_scaling_factor, norm_topk_prob
    )


# ---------------------------------------------------------------------------
# 2. TRAINING MODE (forward + sparse TOP_K Triton backward)
# ---------------------------------------------------------------------------
class _FusedGroupedTopkRouterFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        router_logits: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        top_k: int,
        n_group: int,
        topk_group: int,
        routed_scaling_factor: float,
        norm_topk_prob: bool,
    ):
        indices, weights = _triton_forward(
            router_logits, e_score_correction_bias, top_k, n_group, topk_group, routed_scaling_factor, norm_topk_prob
        )
        ctx.save_for_backward(router_logits, indices)
        ctx.top_k = top_k
        ctx.routed_scaling_factor = routed_scaling_factor
        ctx.norm_topk_prob = norm_topk_prob
        return indices, weights

    @staticmethod
    def backward(ctx, _dindices, dweights):
        router_logits, indices = ctx.saved_tensors
        logits_2d = router_logits.contiguous().view(-1, router_logits.shape[-1])
        dw_2d = dweights.contiguous()
        n_tokens = logits_2d.shape[0]

        dlogits = torch.zeros_like(logits_2d)
        grid = (n_tokens,)
        _fused_grouped_topk_bwd_kernel[grid](
            dw_2d,
            logits_2d,
            indices,
            dlogits,
            dw_2d.stride(0),
            logits_2d.stride(0),
            indices.stride(0),
            dlogits.stride(0),
            ctx.routed_scaling_factor,
            TOP_K=ctx.top_k,
            NORM_TOPK_PROB=ctx.norm_topk_prob,
        )
        return dlogits.view_as(router_logits), None, None, None, None, None, None


def fused_grouped_topk_router_training(
    router_logits: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int = 6,
    n_group: int = 8,
    topk_group: int = 4,
    routed_scaling_factor: float = 2.5,
    norm_topk_prob: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not HAS_TRITON or not router_logits.is_cuda:
        return _pytorch_fallback(
            router_logits, e_score_correction_bias, top_k, n_group, topk_group, routed_scaling_factor, norm_topk_prob
        )
    return _FusedGroupedTopkRouterFn.apply(
        router_logits, e_score_correction_bias, top_k, n_group, topk_group, routed_scaling_factor, norm_topk_prob
    )


# ---------------------------------------------------------------------------
# 3. TORCH.COMPILE MODE (custom_op + fake tensor registration)
# ---------------------------------------------------------------------------
if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_grouped_topk_router", mutates_args=())
    def _compile_op(
        router_logits: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        top_k: int,
        n_group: int,
        topk_group: int,
        routed_scaling_factor: float,
        norm_topk_prob: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return fused_grouped_topk_router_inference(
            router_logits, e_score_correction_bias, top_k, n_group, topk_group, routed_scaling_factor, norm_topk_prob
        )

    @_compile_op.register_fake
    def _compile_op_fake(
        router_logits: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        top_k: int,
        n_group: int,
        topk_group: int,
        routed_scaling_factor: float,
        norm_topk_prob: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_tokens = router_logits.shape[0]
        return (
            torch.empty((n_tokens, top_k), device=router_logits.device, dtype=torch.int64),
            torch.empty((n_tokens, top_k), device=router_logits.device, dtype=torch.float32),
        )


def fused_grouped_topk_router_compile(
    router_logits: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int = 6,
    n_group: int = 8,
    topk_group: int = 4,
    routed_scaling_factor: float = 2.5,
    norm_topk_prob: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(torch.library, "custom_op"):
        return _compile_op(
            router_logits, e_score_correction_bias, top_k, n_group, topk_group, routed_scaling_factor, norm_topk_prob
        )
    return fused_grouped_topk_router_inference(
        router_logits, e_score_correction_bias, top_k, n_group, topk_group, routed_scaling_factor, norm_topk_prob
    )


fused_grouped_topk_router = fused_grouped_topk_router_inference
