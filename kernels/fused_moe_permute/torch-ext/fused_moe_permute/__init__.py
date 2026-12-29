"""Fused Triton kernels for MoE Weighted Unpermute (DeepSeek-V3 / Qwen3-MoE / gpt-oss) - 3 Modes."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_D": 256}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_D": 256}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_D": 512}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_D": 512}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_D": 1024}, num_warps=8, num_stages=2),
        ],
        key=["D", "TOP_K"],
    )
    @triton.jit
    def _moe_unpermute_fwd_kernel(
        exp_ptr,
        inv_ptr,
        w_ptr,
        out_ptr,
        D,
        stride_exp_r,
        stride_inv_n,
        stride_w_n,
        stride_out_n,
        TOP_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tok_idx = tl.program_id(0)
        d_blk = tl.program_id(1)
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for k in range(TOP_K):
            row = tl.load(inv_ptr + tok_idx * stride_inv_n + k)
            w = tl.load(w_ptr + tok_idx * stride_w_n + k).to(tl.float32)
            x = tl.load(
                exp_ptr + row * stride_exp_r + offs_d,
                mask=mask_d,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            acc += w * x

        tl.store(out_ptr + tok_idx * stride_out_n + offs_d, acc, mask=mask_d)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_D": 256}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_D": 512}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_D": 512}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_D": 1024}, num_warps=8, num_stages=2),
        ],
        key=["D", "TOP_K"],
        reset_to_zero=["dw_partial_ptr"],
    )
    @triton.jit
    def _moe_unpermute_bwd_kernel(
        dy_ptr,
        exp_ptr,
        inv_ptr,
        w_ptr,
        dexp_ptr,
        dw_partial_ptr,
        D,
        stride_dy_n,
        stride_exp_r,
        stride_inv_n,
        stride_w_n,
        stride_dwp_n,
        stride_dwp_k,
        TOP_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tok_idx = tl.program_id(0)
        d_blk = tl.program_id(1)
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        dy = tl.load(
            dy_ptr + tok_idx * stride_dy_n + offs_d,
            mask=mask_d,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)

        for k in range(TOP_K):
            row = tl.load(inv_ptr + tok_idx * stride_inv_n + k)
            w = tl.load(w_ptr + tok_idx * stride_w_n + k).to(tl.float32)
            x = tl.load(
                exp_ptr + row * stride_exp_r + offs_d,
                mask=mask_d,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)

            # Each (tok_idx, k) maps to a unique row in expert_out -> zero atomics!
            tl.store(dexp_ptr + row * stride_exp_r + offs_d, dy * w, mask=mask_d)
            dw_part = tl.sum(dy * x, axis=0)
            tl.store(
                dw_partial_ptr + tok_idx * stride_dwp_n + k * stride_dwp_k + d_blk,
                dw_part,
            )

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(expert_out: torch.Tensor, inv_perm: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
    orig_dtype = expert_out.dtype
    N, K = inv_perm.shape
    D = expert_out.shape[-1]
    gathered = expert_out.index_select(0, inv_perm.reshape(-1).long()).view(N, K, D).float()
    return (gathered * topk_weights.float().unsqueeze(-1)).sum(dim=1).to(orig_dtype)


def fused_moe_permute_inference(
    expert_out: torch.Tensor,
    inv_perm: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    if not HAS_TRITON or not expert_out.is_cuda:
        return _pytorch_fallback(expert_out, inv_perm, topk_weights)
    exp_c = expert_out.contiguous()
    inv_c = inv_perm.contiguous()
    w_c = topk_weights.contiguous()
    N, K = inv_c.shape
    D = exp_c.shape[-1]
    out = torch.empty((N, D), device=exp_c.device, dtype=exp_c.dtype)
    _moe_unpermute_fwd_kernel[lambda meta: (N, triton.cdiv(D, meta["BLOCK_D"]))](
        exp_c,
        inv_c,
        w_c,
        out,
        D,
        exp_c.stride(0),
        inv_c.stride(0),
        w_c.stride(0),
        out.stride(0),
        TOP_K=K,
    )
    return out


class _FusedMoEPermuteFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, expert_out: torch.Tensor, inv_perm: torch.Tensor, topk_weights: torch.Tensor):
        ctx.save_for_backward(expert_out, inv_perm, topk_weights)
        return fused_moe_permute_inference(expert_out, inv_perm, topk_weights)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        expert_out, inv_perm, topk_weights = ctx.saved_tensors
        dy_c = dy.contiguous()
        exp_c = expert_out.contiguous()
        inv_c = inv_perm.contiguous()
        w_c = topk_weights.contiguous()
        N, K = inv_c.shape
        D = exp_c.shape[-1]
        dexp = torch.empty_like(exp_c)
        # Max possible d_blocks across autotune configs (min BLOCK_D=256)
        max_d_blocks = triton.cdiv(D, 256)
        dw_partial = torch.zeros((N, K, max_d_blocks), device=exp_c.device, dtype=torch.float32)
        _moe_unpermute_bwd_kernel[lambda meta: (N, triton.cdiv(D, meta["BLOCK_D"]))](
            dy_c,
            exp_c,
            inv_c,
            w_c,
            dexp,
            dw_partial,
            D,
            dy_c.stride(0),
            exp_c.stride(0),
            inv_c.stride(0),
            w_c.stride(0),
            dw_partial.stride(0),
            dw_partial.stride(1),
            TOP_K=K,
        )
        dw = dw_partial.sum(dim=-1).to(w_c.dtype)
        return dexp, None, dw


def fused_moe_permute_training(
    expert_out: torch.Tensor,
    inv_perm: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    if not HAS_TRITON or not expert_out.is_cuda:
        return _pytorch_fallback(expert_out, inv_perm, topk_weights)
    return _FusedMoEPermuteFn.apply(expert_out, inv_perm, topk_weights)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_moe_permute", mutates_args=())
    def _compile_op(
        expert_out: torch.Tensor,
        inv_perm: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        return fused_moe_permute_inference(expert_out, inv_perm, topk_weights)

    @_compile_op.register_fake
    def _compile_op_fake(expert_out, inv_perm, topk_weights):
        return torch.empty(
            (inv_perm.shape[0], expert_out.shape[-1]),
            device=expert_out.device,
            dtype=expert_out.dtype,
        )


def fused_moe_permute_compile(
    expert_out: torch.Tensor,
    inv_perm: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    if hasattr(torch.library, "custom_op"):
        return _compile_op(expert_out, inv_perm, topk_weights)
    return fused_moe_permute_inference(expert_out, inv_perm, topk_weights)


fused_moe_permute = fused_moe_permute_inference
