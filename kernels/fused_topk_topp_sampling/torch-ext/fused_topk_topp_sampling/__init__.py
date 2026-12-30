"""Fused Triton Top-K + Top-P (Nucleus) + Gumbel-Max Sampling (Eliminates Full-Vocab Sort) - 3 Modes."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=2, num_stages=1),
            triton.Config({}, num_warps=4, num_stages=1),
        ],
        key=["K"],
    )
    @triton.jit
    def _topp_gumbel_sample_kernel(
        vals_ptr,
        idx_ptr,
        u_ptr,
        out_ptr,
        stride_b,
        inv_temp,
        top_p,
        K: tl.constexpr,
    ):
        b_idx = tl.program_id(0)
        offs_k = tl.arange(0, K)
        base = b_idx * stride_b

        # Load sorted top-K logits + uniform noise in SRAM
        v = tl.load(vals_ptr + base + offs_k).to(tl.float32) * inv_temp
        u = tl.load(u_ptr + base + offs_k).to(tl.float32)
        u = tl.minimum(tl.maximum(u, 1e-7), 1.0 - 1e-7)

        # Softmax + cumulative sum in SRAM
        m = tl.max(v, axis=0)
        e = tl.exp(v - m)
        p = e / tl.sum(e, axis=0)
        cum_p = tl.cumsum(p, axis=0)

        keep = ((cum_p - p) < top_p) | (offs_k == 0)
        gumbel = -tl.log(-tl.log(u))
        score = tl.where(keep, v + gumbel, float("-inf"))

        best_pos = tl.argmax(score, axis=0)
        tok = tl.load(idx_ptr + base + best_pos)
        tl.store(out_ptr + b_idx, tok)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(logits, uniform_noise, temperature=0.8, top_k=64, top_p=0.9):
    vals, idx = torch.topk(logits.float(), k=top_k, dim=-1, largest=True, sorted=True)
    vals = vals / temperature
    probs = torch.softmax(vals, dim=-1)
    keep = (torch.cumsum(probs, dim=-1) - probs) < top_p
    keep[:, 0] = True
    gumbel = -torch.log(-torch.log(uniform_noise.float().clamp(1e-7, 1.0 - 1e-7)))
    best_pos = (vals.masked_fill(~keep, float("-inf")) + gumbel).argmax(dim=-1, keepdim=True)
    return idx.gather(-1, best_pos).squeeze(-1)


def fused_topk_topp_sampling_inference(
    logits: torch.Tensor,
    uniform_noise: torch.Tensor,
    temperature: float = 0.8,
    top_k: int = 64,
    top_p: float = 0.9,
) -> torch.Tensor:
    if not HAS_TRITON or not logits.is_cuda:
        return _pytorch_fallback(logits, uniform_noise, temperature, top_k, top_p)
    # O(V) topk instead of O(V log V) full-vocab sort, then 1 fused Triton kernel in SRAM
    vals, idx = torch.topk(logits, k=top_k, dim=-1, largest=True, sorted=True)
    vals_c = vals.contiguous()
    idx_c = idx.contiguous()
    u_c = uniform_noise.contiguous()
    B = vals_c.shape[0]
    out = torch.empty((B,), device=logits.device, dtype=torch.int64)
    _topp_gumbel_sample_kernel[(B,)](
        vals_c, idx_c, u_c, out, vals_c.stride(0), 1.0 / temperature, top_p, K=top_k
    )
    return out


def fused_topk_topp_sampling_training(logits, uniform_noise, temperature=0.8, top_k=64, top_p=0.9):
    return fused_topk_topp_sampling_inference(logits, uniform_noise, temperature, top_k, top_p)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_topk_topp_sampling", mutates_args=())
    def _compile_op(
        logits: torch.Tensor,
        uniform_noise: torch.Tensor,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> torch.Tensor:
        return fused_topk_topp_sampling_inference(logits, uniform_noise, temperature, top_k, top_p)

    @_compile_op.register_fake
    def _compile_op_fake(logits, uniform_noise, temperature, top_k, top_p):
        return torch.empty((logits.shape[0],), device=logits.device, dtype=torch.int64)


def fused_topk_topp_sampling_compile(logits, uniform_noise, temperature=0.8, top_k=64, top_p=0.9):
    if hasattr(torch.library, "custom_op"):
        return _compile_op(logits, uniform_noise, temperature, top_k, top_p)
    return fused_topk_topp_sampling_inference(logits, uniform_noise, temperature, top_k, top_p)


fused_topk_topp_sampling = fused_topk_topp_sampling_inference
