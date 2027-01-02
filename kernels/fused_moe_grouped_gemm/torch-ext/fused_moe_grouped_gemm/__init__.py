"""Fused Triton MoE Grouped-GEMM (DeepSeek-V3 / Qwen3-MoE / gpt-oss / Inkling / Ergo) - 3 Modes."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=3),
        ],
        key=["K", "N", "E"],
    )
    @triton.jit
    def _moe_grouped_gemm_fwd_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        offsets_ptr,
        K,
        N,
        E,
        stride_xm,
        stride_we,
        stride_wn,
        stride_om,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        # Grid: (E, max_m_tiles, cdiv(N, BLOCK_N))
        e_idx = tl.program_id(0)
        m_tile = tl.program_id(1)
        n_tile = tl.program_id(2)

        start_m = tl.load(offsets_ptr + e_idx)
        end_m = tl.load(offsets_ptr + e_idx + 1)
        m_base = start_m + m_tile * BLOCK_M
        if m_base >= end_m:
            return

        offs_m = m_base + tl.arange(0, BLOCK_M)
        offs_n = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < end_m
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        w_e = w_ptr + e_idx.to(tl.int64) * stride_we

        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            # Load W[e, n, k] transposed to [K, N] with evict_first so weights don't thrash L2
            w = tl.load(
                w_e + offs_n[None, :] * stride_wn + offs_k[:, None],
                mask=mask_n[None, :] & mask_k[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            acc += tl.dot(x, w)

        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 32, "BLOCK_K": 64, "BLOCK_N": 32}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 128, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        ],
        key=["K", "N", "E"],
    )
    @triton.jit
    def _moe_grouped_gemm_bwd_dx_kernel(
        dy_ptr,
        w_ptr,
        dx_ptr,
        offsets_ptr,
        K,
        N,
        E,
        stride_dym,
        stride_we,
        stride_wn,
        stride_dxm,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        e_idx = tl.program_id(0)
        m_tile = tl.program_id(1)
        k_tile = tl.program_id(2)

        start_m = tl.load(offsets_ptr + e_idx)
        end_m = tl.load(offsets_ptr + e_idx + 1)
        m_base = start_m + m_tile * BLOCK_M
        if m_base >= end_m:
            return

        offs_m = m_base + tl.arange(0, BLOCK_M)
        offs_k = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_m = offs_m < end_m
        mask_k = offs_k < K

        acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
        w_e = w_ptr + e_idx.to(tl.int64) * stride_we

        for n_start in range(0, N, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            dy = tl.load(
                dy_ptr + offs_m[:, None] * stride_dym + offs_n[None, :],
                mask=mask_m[:, None] & mask_n[None, :],
                other=0.0,
            )
            w = tl.load(
                w_e + offs_n[:, None] * stride_wn + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            acc += tl.dot(dy, w)

        tl.store(
            dx_ptr + offs_m[:, None] * stride_dxm + offs_k[None, :],
            acc,
            mask=mask_m[:, None] & mask_k[None, :],
        )

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_N": 32, "BLOCK_K": 64, "BLOCK_M": 32}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_N": 64, "BLOCK_K": 64, "BLOCK_M": 32}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_N": 64, "BLOCK_K": 128, "BLOCK_M": 32}, num_warps=4, num_stages=2),
        ],
        key=["K", "N", "E"],
    )
    @triton.jit
    def _moe_grouped_gemm_bwd_dw_kernel(
        dy_ptr,
        x_ptr,
        dw_ptr,
        offsets_ptr,
        K,
        N,
        E,
        stride_dym,
        stride_xm,
        stride_dwe,
        stride_dwn,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        e_idx = tl.program_id(0)
        n_tile = tl.program_id(1)
        k_tile = tl.program_id(2)

        start_m = tl.load(offsets_ptr + e_idx)
        end_m = tl.load(offsets_ptr + e_idx + 1)

        offs_n = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_n = offs_n < N
        mask_k = offs_k < K

        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        m_cur = start_m
        while m_cur < end_m:
            offs_m = m_cur + tl.arange(0, BLOCK_M)
            mask_m = offs_m < end_m
            # dy^T: [N, M]
            dy_t = tl.load(
                dy_ptr + offs_m[None, :] * stride_dym + offs_n[:, None],
                mask=mask_m[None, :] & mask_n[:, None],
                other=0.0,
            )
            # x: [M, K]
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            acc += tl.dot(dy_t, x)
            m_cur += BLOCK_M

        dw_e = dw_ptr + e_idx.to(tl.int64) * stride_dwe
        tl.store(
            dw_e + offs_n[:, None] * stride_dwn + offs_k[None, :],
            acc,
            mask=mask_n[:, None] & mask_k[None, :],
        )

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(x: torch.Tensor, w: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    M = x.shape[0]
    E, N, _ = w.shape
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    offsets_list = offsets.tolist()
    for e in range(E):
        s, t = offsets_list[e], offsets_list[e + 1]
        if t > s:
            out[s:t] = F.linear(x[s:t], w[e])
    return out


def fused_moe_grouped_gemm_inference(
    x: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
    max_tokens_per_expert: int = 0,
) -> torch.Tensor:
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, w, offsets)
    x_c = x.contiguous()
    w_c = w.contiguous()
    off_c = offsets.contiguous()
    M, K = x_c.shape
    E, N, _ = w_c.shape
    out = torch.empty((M, N), device=x_c.device, dtype=x_c.dtype)
    if M == 0 or E == 0:
        return out
    max_m = max_tokens_per_expert if max_tokens_per_expert > 0 else M
    _moe_grouped_gemm_fwd_kernel[
        lambda meta: (E, triton.cdiv(max_m, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))
    ](
        x_c,
        w_c,
        out,
        off_c,
        K,
        N,
        E,
        x_c.stride(0),
        w_c.stride(0),
        w_c.stride(1),
        out.stride(0),
    )
    return out


class _FusedMoEGroupedGEMMFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, offsets: torch.Tensor, max_tokens_per_expert: int):
        ctx.save_for_backward(x, w, offsets)
        ctx.max_tokens_per_expert = max_tokens_per_expert
        return fused_moe_grouped_gemm_inference(x, w, offsets, max_tokens_per_expert)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, w, offsets = ctx.saved_tensors
        dy_c, x_c, w_c, off_c = dy.contiguous(), x.contiguous(), w.contiguous(), offsets.contiguous()
        M, K = x_c.shape
        E, N, _ = w_c.shape
        dx = torch.empty_like(x_c)
        dw = torch.empty_like(w_c)
        if M == 0 or E == 0:
            dw.zero_()
            return dx, dw, None, None
        max_m = ctx.max_tokens_per_expert if ctx.max_tokens_per_expert > 0 else M

        _moe_grouped_gemm_bwd_dx_kernel[
            lambda meta: (E, triton.cdiv(max_m, meta["BLOCK_M"]), triton.cdiv(K, meta["BLOCK_K"]))
        ](
            dy_c,
            w_c,
            dx,
            off_c,
            K,
            N,
            E,
            dy_c.stride(0),
            w_c.stride(0),
            w_c.stride(1),
            dx.stride(0),
        )
        _moe_grouped_gemm_bwd_dw_kernel[
            lambda meta: (E, triton.cdiv(N, meta["BLOCK_N"]), triton.cdiv(K, meta["BLOCK_K"]))
        ](
            dy_c,
            x_c,
            dw,
            off_c,
            K,
            N,
            E,
            dy_c.stride(0),
            x_c.stride(0),
            dw.stride(0),
            dw.stride(1),
        )
        return dx, dw, None, None


def fused_moe_grouped_gemm_training(
    x: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
    max_tokens_per_expert: int = 0,
) -> torch.Tensor:
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, w, offsets)
    return _FusedMoEGroupedGEMMFn.apply(x, w, offsets, max_tokens_per_expert)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_moe_grouped_gemm", mutates_args=())
    def _compile_op(
        x: torch.Tensor,
        w: torch.Tensor,
        offsets: torch.Tensor,
        max_tokens_per_expert: int,
    ) -> torch.Tensor:
        return fused_moe_grouped_gemm_inference(x, w, offsets, max_tokens_per_expert)

    @_compile_op.register_fake
    def _compile_op_fake(x, w, offsets, max_tokens_per_expert):
        return torch.empty((x.shape[0], w.shape[1]), device=x.device, dtype=x.dtype)


def fused_moe_grouped_gemm_compile(
    x: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
    max_tokens_per_expert: int = 0,
) -> torch.Tensor:
    if hasattr(torch.library, "custom_op"):
        return _compile_op(x, w, offsets, max_tokens_per_expert)
    return fused_moe_grouped_gemm_inference(x, w, offsets, max_tokens_per_expert)


fused_moe_grouped_gemm = fused_moe_grouped_gemm_inference
