"""Fused Triton FP8 Block-Wise Dynamic Quantization (DeepSeek-V3 / Qwen3 / Llama-4) - 3 Modes."""

from __future__ import annotations

import torch

FP8_MAX = 448.0

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCKS_PER_PROG": 4}, num_warps=4, num_stages=1),
            triton.Config({"BLOCKS_PER_PROG": 8}, num_warps=4, num_stages=2),
            triton.Config({"BLOCKS_PER_PROG": 16}, num_warps=8, num_stages=2),
            triton.Config({"BLOCKS_PER_PROG": 32}, num_warps=8, num_stages=2),
        ],
        key=["BLOCK_SIZE"],
    )
    @triton.jit
    def _fp8_block_quant_fwd_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        n_blocks,
        BLOCK_SIZE: tl.constexpr,
        BLOCKS_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b_start = pid * BLOCKS_PER_PROG
        offs_b = b_start + tl.arange(0, BLOCKS_PER_PROG)
        offs_k = tl.arange(0, BLOCK_SIZE)
        mask_b = offs_b < n_blocks

        ptrs = offs_b[:, None] * BLOCK_SIZE + offs_k[None, :]
        x = tl.load(
            x_ptr + ptrs,
            mask=mask_b[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)

        amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12)
        scale = amax / 448.0
        inv_scale = 1.0 / scale
        q = tl.minimum(tl.maximum(x * inv_scale[:, None], -448.0), 448.0).to(tl.float8e4nv)

        tl.store(q_ptr + ptrs, q, mask=mask_b[:, None])
        tl.store(s_ptr + offs_b, scale, mask=mask_b)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(x: torch.Tensor, block_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = x.shape
    K = orig_shape[-1]
    xf = x.float().view(*orig_shape[:-1], K // block_size, block_size)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scales = (amax / FP8_MAX).squeeze(-1)
    q = (xf / (amax / FP8_MAX)).clamp(-FP8_MAX, FP8_MAX).view(orig_shape)
    return q.to(torch.float8_e4m3fn), scales


def fused_fp8_block_quant_inference(
    x: torch.Tensor,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, block_size)
    x_c = x.contiguous()
    orig_shape = x_c.shape
    K = orig_shape[-1]
    n_blocks = x_c.numel() // block_size
    q = torch.empty(orig_shape, device=x_c.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((*orig_shape[:-1], K // block_size), device=x_c.device, dtype=torch.float32)
    _fp8_block_quant_fwd_kernel[lambda meta: (triton.cdiv(n_blocks, meta["BLOCKS_PER_PROG"]),)](
        x_c.view(-1),
        q.view(-1),
        scales.view(-1),
        n_blocks,
        BLOCK_SIZE=block_size,
    )
    return q, scales


class _FusedFP8BlockQuantSTEFn(torch.autograd.Function):
    """Differentiable Straight-Through Estimator (STE) FP8 fake-quant for QAT / FP8 training."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, block_size: int):
        q, scales = fused_fp8_block_quant_inference(x, block_size)
        orig_shape = x.shape
        K = orig_shape[-1]
        deq = (q.float().view(*orig_shape[:-1], K // block_size, block_size) * scales.unsqueeze(-1)).view(orig_shape)
        return deq.to(x.dtype)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        return dy, None


def fused_fp8_block_quant_training(x: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    if not HAS_TRITON or not x.is_cuda:
        q, s = _pytorch_fallback(x, block_size)
        orig_shape = x.shape
        K = orig_shape[-1]
        return (q.float().view(*orig_shape[:-1], K // block_size, block_size) * s.unsqueeze(-1)).view(orig_shape).to(x.dtype)
    return _FusedFP8BlockQuantSTEFn.apply(x, block_size)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_fp8_block_quant", mutates_args=())
    def _compile_op(x: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        return fused_fp8_block_quant_inference(x, block_size)

    @_compile_op.register_fake
    def _compile_op_fake(x, block_size):
        return (
            torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty((*x.shape[:-1], x.shape[-1] // block_size), device=x.device, dtype=torch.float32),
        )


def fused_fp8_block_quant_compile(x: torch.Tensor, block_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(torch.library, "custom_op"):
        return _compile_op(x, block_size)
    return fused_fp8_block_quant_inference(x, block_size)


fused_fp8_block_quant = fused_fp8_block_quant_inference
