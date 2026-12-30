"""Fused Triton Logits Processor (Temperature + Repetition/Frequency Penalty) - 3 Modes."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_V": 1024}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_V": 2048}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_V": 4096}, num_warps=8, num_stages=2),
        ],
        key=["V"],
    )
    @triton.jit
    def _logits_proc_fwd_kernel(
        logits_ptr,
        counts_ptr,
        out_ptr,
        V,
        stride_b,
        inv_temp,
        rep_penalty,
        inv_rep_penalty,
        freq_penalty,
        BLOCK_V: tl.constexpr,
    ):
        b_idx = tl.program_id(0)
        v_blk = tl.program_id(1)
        offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = offs_v < V
        base = b_idx * stride_b

        x = tl.load(logits_ptr + base + offs_v, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        c = tl.load(counts_ptr + base + offs_v, mask=mask, other=0, eviction_policy="evict_first").to(tl.float32)

        seen = c > 0.0
        penalized = tl.where(x < 0.0, x * rep_penalty, x * inv_rep_penalty) - freq_penalty * c
        y = tl.where(seen, penalized, x) * inv_temp
        tl.store(out_ptr + base + offs_v, y, mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_V": 1024}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_V": 2048}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_V": 4096}, num_warps=8, num_stages=2),
        ],
        key=["V"],
    )
    @triton.jit
    def _logits_proc_bwd_kernel(
        dy_ptr,
        logits_ptr,
        counts_ptr,
        dx_ptr,
        V,
        stride_b,
        inv_temp,
        rep_penalty,
        inv_rep_penalty,
        BLOCK_V: tl.constexpr,
    ):
        b_idx = tl.program_id(0)
        v_blk = tl.program_id(1)
        offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = offs_v < V
        base = b_idx * stride_b

        dy = tl.load(dy_ptr + base + offs_v, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        x = tl.load(logits_ptr + base + offs_v, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        c = tl.load(counts_ptr + base + offs_v, mask=mask, other=0, eviction_policy="evict_first").to(tl.float32)

        seen = c > 0.0
        mult = tl.where(seen, tl.where(x < 0.0, rep_penalty, inv_rep_penalty), 1.0)
        tl.store(dx_ptr + base + offs_v, dy * mult * inv_temp, mask=mask)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(logits, token_counts, temperature=0.7, rep_penalty=1.15, freq_penalty=0.1):
    x = logits.float()
    c = token_counts.float()
    penalized = torch.where(x < 0, x * rep_penalty, x / rep_penalty) - freq_penalty * c
    return (torch.where(c > 0, penalized, x) / temperature).to(logits.dtype)


def fused_logits_processor_inference(
    logits: torch.Tensor,
    token_counts: torch.Tensor,
    temperature: float = 0.7,
    rep_penalty: float = 1.15,
    freq_penalty: float = 0.1,
) -> torch.Tensor:
    if not HAS_TRITON or not logits.is_cuda:
        return _pytorch_fallback(logits, token_counts, temperature, rep_penalty, freq_penalty)
    l_c, c_c = logits.contiguous(), token_counts.contiguous()
    B, V = l_c.shape
    out = torch.empty_like(l_c)
    _logits_proc_fwd_kernel[lambda meta: (B, triton.cdiv(V, meta["BLOCK_V"]))](
        l_c, c_c, out, V, l_c.stride(0), 1.0 / temperature, rep_penalty, 1.0 / rep_penalty, freq_penalty
    )
    return out


class _FusedLogitsProcFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, token_counts, temperature: float, rep_penalty: float, freq_penalty: float):
        ctx.save_for_backward(logits, token_counts)
        ctx.params = (temperature, rep_penalty)
        return fused_logits_processor_inference(logits, token_counts, temperature, rep_penalty, freq_penalty)

    @staticmethod
    def backward(ctx, dy):
        logits, token_counts = ctx.saved_tensors
        temperature, rep_penalty = ctx.params
        dy_c, l_c, c_c = dy.contiguous(), logits.contiguous(), token_counts.contiguous()
        B, V = l_c.shape
        dx = torch.empty_like(l_c)
        _logits_proc_bwd_kernel[lambda meta: (B, triton.cdiv(V, meta["BLOCK_V"]))](
            dy_c, l_c, c_c, dx, V, l_c.stride(0), 1.0 / temperature, rep_penalty, 1.0 / rep_penalty
        )
        return dx, None, None, None, None


def fused_logits_processor_training(
    logits: torch.Tensor,
    token_counts: torch.Tensor,
    temperature: float = 0.7,
    rep_penalty: float = 1.15,
    freq_penalty: float = 0.1,
) -> torch.Tensor:
    if not HAS_TRITON or not logits.is_cuda:
        return _pytorch_fallback(logits, token_counts, temperature, rep_penalty, freq_penalty)
    return _FusedLogitsProcFn.apply(logits, token_counts, temperature, rep_penalty, freq_penalty)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_logits_processor", mutates_args=())
    def _compile_op(
        logits: torch.Tensor,
        token_counts: torch.Tensor,
        temperature: float,
        rep_penalty: float,
        freq_penalty: float,
    ) -> torch.Tensor:
        return fused_logits_processor_inference(logits, token_counts, temperature, rep_penalty, freq_penalty)

    @_compile_op.register_fake
    def _compile_op_fake(logits, token_counts, temperature, rep_penalty, freq_penalty):
        return torch.empty_like(logits)


def fused_logits_processor_compile(
    logits: torch.Tensor,
    token_counts: torch.Tensor,
    temperature: float = 0.7,
    rep_penalty: float = 1.15,
    freq_penalty: float = 0.1,
) -> torch.Tensor:
    if hasattr(torch.library, "custom_op"):
        return _compile_op(logits, token_counts, temperature, rep_penalty, freq_penalty)
    return fused_logits_processor_inference(logits, token_counts, temperature, rep_penalty, freq_penalty)


fused_logits_processor = fused_logits_processor_inference
