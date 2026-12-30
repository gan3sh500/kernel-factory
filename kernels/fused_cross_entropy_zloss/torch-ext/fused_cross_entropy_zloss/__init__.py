"""Fused Triton Cross-Entropy + Logit Z-Loss (Zero [N, V] HBM Intermediates) - 3 Modes."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_V": 1024}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_V": 2048}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_V": 4096}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_V": 8192}, num_warps=8, num_stages=2),
        ],
        key=["V"],
    )
    @triton.jit
    def _ce_zloss_fwd_kernel(
        logits_ptr,
        targets_ptr,
        loss_ptr,
        lse_ptr,
        V,
        stride_row,
        z_weight,
        ignore_index,
        SAVE_LSE: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        tgt = tl.load(targets_ptr + row)
        if tgt == ignore_index:
            tl.store(loss_ptr + row, 0.0)
            if SAVE_LSE:
                tl.store(lse_ptr + row, 0.0)
            return

        row_ptr = logits_ptr + row * stride_row
        m = tl.full((), float("-inf"), dtype=tl.float32)
        l = tl.zeros((), dtype=tl.float32)

        for v_start in range(0, V, BLOCK_V):
            offs = v_start + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(
                row_ptr + offs,
                mask=mask,
                other=float("-inf"),
                eviction_policy="evict_first",
            ).to(tl.float32)
            m_blk = tl.max(x, axis=0)
            m_new = tl.maximum(m, m_blk)
            l = l * tl.exp(m - m_new) + tl.sum(tl.where(mask, tl.exp(x - m_new), 0.0), axis=0)
            m = m_new

        lse = m + tl.log(l)
        x_tgt = tl.load(row_ptr + tgt).to(tl.float32)
        loss = (lse - x_tgt) + z_weight * (lse * lse)
        tl.store(loss_ptr + row, loss)
        if SAVE_LSE:
            tl.store(lse_ptr + row, lse)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_V": 1024}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_V": 2048}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_V": 4096}, num_warps=8, num_stages=2),
        ],
        key=["V"],
    )
    @triton.jit
    def _ce_zloss_bwd_kernel(
        logits_ptr,
        targets_ptr,
        lse_ptr,
        dloss_ptr,
        dlogits_ptr,
        V,
        stride_row,
        z_weight,
        inv_valid,
        ignore_index,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        tgt = tl.load(targets_ptr + row)
        row_ptr = logits_ptr + row * stride_row
        drow_ptr = dlogits_ptr + row * stride_row

        if tgt == ignore_index:
            for v_start in range(0, V, BLOCK_V):
                offs = v_start + tl.arange(0, BLOCK_V)
                tl.store(drow_ptr + offs, 0.0, mask=offs < V)
            return

        lse = tl.load(lse_ptr + row)
        scale = tl.load(dloss_ptr).to(tl.float32) * inv_valid
        # d(lse - x_tgt + z_w * lse^2)/dx_v = (1 + 2 * z_w * lse) * p_v - 1_{v == tgt}
        p_coeff = 1.0 + 2.0 * z_weight * lse

        for v_start in range(0, V, BLOCK_V):
            offs = v_start + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(
                row_ptr + offs,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            p_v = tl.exp(x - lse)
            dx = scale * (p_coeff * p_v - tl.where(offs == tgt, 1.0, 0.0))
            tl.store(drow_ptr + offs, dx, mask=mask)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(logits: torch.Tensor, targets: torch.Tensor, z_loss_weight: float = 1e-4, ignore_index: int = -100):
    lf = logits.float()
    valid = targets != ignore_index
    ce = F.cross_entropy(lf, targets.long(), ignore_index=ignore_index, reduction="none")
    lse = torch.logsumexp(lf, dim=-1)
    return (ce + z_loss_weight * (lse * lse) * valid.float()).sum() / valid.float().sum().clamp(min=1.0)


def fused_cross_entropy_zloss_inference(
    logits: torch.Tensor,
    targets: torch.Tensor,
    z_loss_weight: float = 1e-4,
    ignore_index: int = -100,
) -> torch.Tensor:
    if not HAS_TRITON or not logits.is_cuda:
        return _pytorch_fallback(logits, targets, z_loss_weight, ignore_index)
    l2d = logits.contiguous().view(-1, logits.shape[-1])
    t1d = targets.contiguous().view(-1)
    N, V = l2d.shape
    losses = torch.empty((N,), device=l2d.device, dtype=torch.float32)
    dummy = torch.empty(1, device=l2d.device, dtype=torch.float32)
    _ce_zloss_fwd_kernel[(N,)](
        l2d, t1d, losses, dummy, V, l2d.stride(0), z_loss_weight, ignore_index, SAVE_LSE=False
    )
    valid = (t1d != ignore_index).float().sum().clamp(min=1.0)
    return losses.sum() / valid


class _FusedCEZLossFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets, z_loss_weight: float, ignore_index: int):
        l2d = logits.contiguous().view(-1, logits.shape[-1])
        t1d = targets.contiguous().view(-1)
        N, V = l2d.shape
        losses = torch.empty((N,), device=l2d.device, dtype=torch.float32)
        lse = torch.empty((N,), device=l2d.device, dtype=torch.float32)
        _ce_zloss_fwd_kernel[(N,)](
            l2d, t1d, losses, lse, V, l2d.stride(0), z_loss_weight, ignore_index, SAVE_LSE=True
        )
        valid = (t1d != ignore_index).float().sum().clamp(min=1.0)
        ctx.save_for_backward(l2d, t1d, lse)
        ctx.orig_shape = logits.shape
        ctx.z_loss_weight = z_loss_weight
        ctx.ignore_index = ignore_index
        ctx.inv_valid = float((1.0 / valid).item())
        return losses.sum() / valid

    @staticmethod
    def backward(ctx, dloss):
        l2d, t1d, lse = ctx.saved_tensors
        N, V = l2d.shape
        dlogits = torch.empty_like(l2d)
        _ce_zloss_bwd_kernel[(N,)](
            l2d,
            t1d,
            lse,
            dloss.contiguous(),
            dlogits,
            V,
            l2d.stride(0),
            ctx.z_loss_weight,
            ctx.inv_valid,
            ctx.ignore_index,
        )
        return dlogits.view(ctx.orig_shape), None, None, None


def fused_cross_entropy_zloss_training(
    logits: torch.Tensor,
    targets: torch.Tensor,
    z_loss_weight: float = 1e-4,
    ignore_index: int = -100,
) -> torch.Tensor:
    if not HAS_TRITON or not logits.is_cuda:
        return _pytorch_fallback(logits, targets, z_loss_weight, ignore_index)
    return _FusedCEZLossFn.apply(logits, targets, z_loss_weight, ignore_index)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_cross_entropy_zloss", mutates_args=())
    def _compile_op(
        logits: torch.Tensor,
        targets: torch.Tensor,
        z_loss_weight: float,
        ignore_index: int,
    ) -> torch.Tensor:
        return fused_cross_entropy_zloss_inference(logits, targets, z_loss_weight, ignore_index)

    @_compile_op.register_fake
    def _compile_op_fake(logits, targets, z_loss_weight, ignore_index):
        return torch.empty((), device=logits.device, dtype=torch.float32)


def fused_cross_entropy_zloss_compile(
    logits: torch.Tensor,
    targets: torch.Tensor,
    z_loss_weight: float = 1e-4,
    ignore_index: int = -100,
) -> torch.Tensor:
    if hasattr(torch.library, "custom_op"):
        return _compile_op(logits, targets, z_loss_weight, ignore_index)
    return fused_cross_entropy_zloss_inference(logits, targets, z_loss_weight, ignore_index)


fused_cross_entropy_zloss = fused_cross_entropy_zloss_inference
