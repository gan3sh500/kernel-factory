"""Fused Triton Flow-Matching Velocity Loss (FLUX / Wan2.1 / LTX-2.5 / SD3.5 Training) - 3 Modes."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_SIZE": 2048}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_SIZE": 4096}, num_warps=8, num_stages=2),
        ],
        key=["elems_per_sample"],
        reset_to_zero=["partial_loss_ptr"],
    )
    @triton.jit
    def _flow_matching_loss_fwd_kernel(
        v_ptr,
        x0_ptr,
        noise_ptr,
        w_ptr,
        partial_loss_ptr,
        elems_per_sample,
        stride_p_b,
        BLOCK_SIZE: tl.constexpr,
    ):
        b_idx = tl.program_id(0)
        blk = tl.program_id(1)
        offs = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < elems_per_sample

        base = b_idx * elems_per_sample
        v = tl.load(v_ptr + base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        x0 = tl.load(x0_ptr + base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        n = tl.load(noise_ptr + base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        w = tl.load(w_ptr + b_idx).to(tl.float32)

        diff = v - (n - x0)
        sq = tl.where(mask, w * diff * diff, 0.0)
        tl.store(partial_loss_ptr + b_idx * stride_p_b + blk, tl.sum(sq, axis=0))

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_SIZE": 2048}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_SIZE": 4096}, num_warps=8, num_stages=2),
        ],
        key=["elems_per_sample"],
    )
    @triton.jit
    def _flow_matching_loss_bwd_kernel(
        v_ptr,
        x0_ptr,
        noise_ptr,
        w_ptr,
        dloss_ptr,
        dv_ptr,
        elems_per_sample,
        inv_total_elems,
        BLOCK_SIZE: tl.constexpr,
    ):
        b_idx = tl.program_id(0)
        blk = tl.program_id(1)
        offs = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < elems_per_sample

        base = b_idx * elems_per_sample
        v = tl.load(v_ptr + base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        x0 = tl.load(x0_ptr + base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        n = tl.load(noise_ptr + base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        w = tl.load(w_ptr + b_idx).to(tl.float32)
        dloss = tl.load(dloss_ptr).to(tl.float32)

        dv = (2.0 * inv_total_elems * dloss * w) * (v - (n - x0))
        tl.store(dv_ptr + base + offs, dv, mask=mask)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(v_pred: torch.Tensor, x0: torch.Tensor, noise: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    diff = v_pred.float() - (noise.float() - x0.float())
    w = weights.float().view(-1, *([1] * (v_pred.ndim - 1)))
    return (w * diff * diff).mean()


def fused_flow_matching_loss_inference(
    v_pred: torch.Tensor,
    x0: torch.Tensor,
    noise: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    if not HAS_TRITON or not v_pred.is_cuda:
        return _pytorch_fallback(v_pred, x0, noise, weights)
    v_c, x0_c, n_c, w_c = v_pred.contiguous(), x0.contiguous(), noise.contiguous(), weights.contiguous()
    B = v_c.shape[0]
    elems_per_sample = v_c.numel() // B
    max_blks = triton.cdiv(elems_per_sample, 1024)
    partial = torch.zeros((B, max_blks), device=v_c.device, dtype=torch.float32)
    _flow_matching_loss_fwd_kernel[lambda meta: (B, triton.cdiv(elems_per_sample, meta["BLOCK_SIZE"]))](
        v_c.view(-1), x0_c.view(-1), n_c.view(-1), w_c.view(-1), partial, elems_per_sample, max_blks
    )
    return partial.sum() / v_c.numel()


class _FusedFlowMatchingLossFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v_pred, x0, noise, weights):
        ctx.save_for_backward(v_pred, x0, noise, weights)
        return fused_flow_matching_loss_inference(v_pred, x0, noise, weights)

    @staticmethod
    def backward(ctx, dloss):
        v_pred, x0, noise, weights = ctx.saved_tensors
        v_c, x0_c, n_c, w_c = v_pred.contiguous(), x0.contiguous(), noise.contiguous(), weights.contiguous()
        B = v_c.shape[0]
        elems_per_sample = v_c.numel() // B
        dv = torch.empty_like(v_c)
        _flow_matching_loss_bwd_kernel[lambda meta: (B, triton.cdiv(elems_per_sample, meta["BLOCK_SIZE"]))](
            v_c.view(-1),
            x0_c.view(-1),
            n_c.view(-1),
            w_c.view(-1),
            dloss.contiguous(),
            dv.view(-1),
            elems_per_sample,
            1.0 / v_c.numel(),
        )
        return dv, None, None, None


def fused_flow_matching_loss_training(
    v_pred: torch.Tensor,
    x0: torch.Tensor,
    noise: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    if not HAS_TRITON or not v_pred.is_cuda:
        return _pytorch_fallback(v_pred, x0, noise, weights)
    return _FusedFlowMatchingLossFn.apply(v_pred, x0, noise, weights)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_flow_matching_loss", mutates_args=())
    def _compile_op(
        v_pred: torch.Tensor,
        x0: torch.Tensor,
        noise: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        return fused_flow_matching_loss_inference(v_pred, x0, noise, weights)

    @_compile_op.register_fake
    def _compile_op_fake(v_pred, x0, noise, weights):
        return torch.empty((), device=v_pred.device, dtype=torch.float32)


def fused_flow_matching_loss_compile(
    v_pred: torch.Tensor,
    x0: torch.Tensor,
    noise: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    if hasattr(torch.library, "custom_op"):
        return _compile_op(v_pred, x0, noise, weights)
    return fused_flow_matching_loss_inference(v_pred, x0, noise, weights)


fused_flow_matching_loss = fused_flow_matching_loss_inference
