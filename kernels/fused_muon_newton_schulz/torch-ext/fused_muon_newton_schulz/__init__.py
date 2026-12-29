"""Fused Triton Muon Newton-Schulz Orthogonalization (Symmetric Gram X@X^T + Poly Update) - 3 Modes."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 32, "BLOCK_K": 32, "GROUP_M": 4}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
        ],
        key=["M", "K"],
    )
    @triton.jit
    def _sym_xxt_kernel(
        x_ptr,
        out_ptr,
        M,
        K,
        stride_xm,
        stride_om,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        # L2-swizzled upper-triangle symmetric GEMM (pid_m <= pid_n) -> 2x fewer FLOPs + high L2 reuse
        pid = tl.program_id(0)
        num_tiles = tl.cdiv(M, BLOCK_M)
        num_pid_in_group = GROUP_M * num_tiles
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_tiles - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
        if pid_m > pid_n:
            return

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        mask_n = offs_n < M

        acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            xm = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            xn = tl.load(
                x_ptr + offs_n[:, None] * stride_xm + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            acc += tl.dot(xm, tl.trans(xn))

        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )
        if pid_m != pid_n:
            tl.store(
                out_ptr + offs_n[:, None] * stride_om + offs_m[None, :],
                tl.trans(acc),
                mask=mask_n[:, None] & mask_m[None, :],
            )

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 32, "BLOCK_K": 32, "GROUP_M": 4}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
        ],
        key=["M"],
    )
    @triton.jit
    def _sym_poly_b_kernel(
        a_ptr,
        b_ptr,
        M,
        stride_am,
        stride_bm,
        coeff_b,
        coeff_c,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        # L2-swizzled symmetric B = coeff_b * A + coeff_c * (A @ A) on upper triangle -> 2x fewer FLOPs
        pid = tl.program_id(0)
        num_tiles = tl.cdiv(M, BLOCK_M)
        num_pid_in_group = GROUP_M * num_tiles
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_tiles - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
        if pid_m > pid_n:
            return

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        mask_n = offs_n < M

        acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)
        for k_start in range(0, M, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < M
            am = tl.load(
                a_ptr + offs_m[:, None] * stride_am + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            an = tl.load(
                a_ptr + offs_n[:, None] * stride_am + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            acc += tl.dot(am, tl.trans(an))

        a_mn = tl.load(
            a_ptr + offs_m[:, None] * stride_am + offs_n[None, :],
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        res = coeff_b * a_mn + coeff_c * acc

        tl.store(
            b_ptr + offs_m[:, None] * stride_bm + offs_n[None, :],
            res,
            mask=mask_m[:, None] & mask_n[None, :],
        )
        if pid_m != pid_n:
            tl.store(
                b_ptr + offs_n[:, None] * stride_bm + offs_m[None, :],
                tl.trans(res),
                mask=mask_n[:, None] & mask_m[None, :],
            )

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_dtype = G.dtype
    X = G
    transposed = X.shape[-2] > X.shape[-1]
    if transposed:
        X = X.transpose(-2, -1)
    X = X / (X.float().norm() + eps).to(X.dtype)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(orig_dtype)


def fused_muon_newton_schulz_inference(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    if not HAS_TRITON or not G.is_cuda:
        return _pytorch_fallback(G, steps, eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_dtype = G.dtype
    transposed = G.shape[-2] > G.shape[-1]
    X = G.transpose(-2, -1).contiguous() if transposed else G.contiguous()
    X = (X / (X.float().norm() + eps)).to(orig_dtype)
    M, K = X.shape
    A = torch.empty((M, M), device=X.device, dtype=orig_dtype)
    B = torch.empty((M, M), device=X.device, dtype=orig_dtype)
    X_next = torch.empty_like(X)

    for _ in range(steps):
        _sym_xxt_kernel[lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(M, meta["BLOCK_M"]),)](
            X, A, M, K, X.stride(0), A.stride(0)
        )
        _sym_poly_b_kernel[lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(M, meta["BLOCK_M"]),)](
            A, B, M, A.stride(0), B.stride(0), b, c
        )
        # X_next = a * X + B @ X via cuBLAS addmm (zero per-step allocation)
        torch.addmm(X, B, X, beta=a, alpha=1.0, out=X_next)
        X, X_next = X_next, X

    return X.transpose(-2, -1).contiguous() if transposed else X


def fused_muon_newton_schulz_training(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    # Optimizer step is non-differentiable in standard Muon; if grad is required, use differentiable fallback
    if G.requires_grad:
        return _pytorch_fallback(G, steps, eps)
    return fused_muon_newton_schulz_inference(G, steps, eps)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_muon_newton_schulz", mutates_args=())
    def _compile_op(G: torch.Tensor, steps: int, eps: float) -> torch.Tensor:
        return fused_muon_newton_schulz_inference(G, steps, eps)

    @_compile_op.register_fake
    def _compile_op_fake(G, steps, eps):
        return torch.empty_like(G)


def fused_muon_newton_schulz_compile(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    if hasattr(torch.library, "custom_op"):
        return _compile_op(G, steps, eps)
    return fused_muon_newton_schulz_inference(G, steps, eps)


fused_muon_newton_schulz = fused_muon_newton_schulz_inference
