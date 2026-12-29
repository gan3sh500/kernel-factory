"""Fused Triton W4A16 (Int4 Dequant-on-the-fly + GEMM) for QLoRA / Fast Decode - 3 Modes."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_N": 32, "BLOCK_KB": 128}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_N": 64, "BLOCK_KB": 128}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_N": 64, "BLOCK_KB": 256}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_N": 128, "BLOCK_KB": 128}, num_warps=8, num_stages=3),
        ],
        key=["M", "N", "K", "GROUP_SIZE"],
    )
    @triton.jit
    def _w4a16_decode_fwd_kernel(
        x_ptr,
        qw_ptr,
        s_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_qwn,
        stride_sn,
        stride_om,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_KB: tl.constexpr,
    ):
        # Single-load byte-unpacking kernel for decode / small-batch (M <= 16)
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        half_K = K // 2
        half_G = GROUP_SIZE // 2

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        x_row = x_ptr + pid_m * stride_xm

        for kb_start in range(0, half_K, BLOCK_KB):
            offs_kb = kb_start + tl.arange(0, BLOCK_KB)
            mask_kb = offs_kb < half_K

            # Load each packed uint8 byte ONCE and unpack both nibbles in registers
            qw_byte = tl.load(
                qw_ptr + offs_n[:, None] * stride_qwn + offs_kb[None, :],
                mask=mask_n[:, None] & mask_kb[None, :],
                other=0,
                eviction_policy="evict_first",
            )
            q_lo = ((qw_byte & 0xF).to(tl.int32) - 8).to(tl.float32)
            q_hi = (((qw_byte >> 4) & 0xF).to(tl.int32) - 8).to(tl.float32)

            g_idx = offs_kb // half_G
            scale = tl.load(
                s_ptr + offs_n[:, None] * stride_sn + g_idx[None, :],
                mask=mask_n[:, None] & mask_kb[None, :],
                other=0.0,
            ).to(tl.float32)

            x_lo = tl.load(x_row + offs_kb * 2, mask=mask_kb, other=0.0).to(tl.float32)
            x_hi = tl.load(x_row + offs_kb * 2 + 1, mask=mask_kb, other=0.0).to(tl.float32)

            acc += tl.sum((q_lo * x_lo[None, :] + q_hi * x_hi[None, :]) * scale, axis=1)

        tl.store(out_ptr + pid_m * stride_om + offs_n, acc, mask=mask_n)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=8, num_stages=3),
        ],
        key=["M", "N", "K", "GROUP_SIZE"],
    )
    @triton.jit
    def _w4a16_fwd_kernel(
        x_ptr,
        qw_ptr,
        s_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_qwn,
        stride_sn,
        stride_om,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        in_dtype = x_ptr.dtype.element_ty

        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )

            # Unpack 4-bit weights on-the-fly: byte index = offs_k // 2, shift = (offs_k % 2) * 4
            k_byte = offs_k // 2
            k_shift = (offs_k % 2) * 4
            qw_byte = tl.load(
                qw_ptr + offs_n[None, :] * stride_qwn + k_byte[:, None],
                mask=mask_n[None, :] & mask_k[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            q_val = ((qw_byte >> k_shift[:, None]) & 0xF).to(tl.int32) - 8
            g_idx = offs_k // GROUP_SIZE
            scale = tl.load(
                s_ptr + offs_n[None, :] * stride_sn + g_idx[:, None],
                mask=mask_n[None, :] & mask_k[:, None],
                other=0.0,
            ).to(tl.float32)
            w = (q_val.to(tl.float32) * scale).to(in_dtype)
            acc += tl.dot(x, w)

        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 16, "BLOCK_K": 64, "BLOCK_N": 64}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 32, "BLOCK_K": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 64, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        ],
        key=["M", "N", "K", "GROUP_SIZE"],
    )
    @triton.jit
    def _w4a16_bwd_dx_kernel(
        dy_ptr,
        qw_ptr,
        s_ptr,
        dx_ptr,
        M,
        N,
        K,
        stride_dym,
        stride_qwn,
        stride_sn,
        stride_dxm,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_k = offs_k < K

        k_byte = offs_k // 2
        k_shift = (offs_k % 2) * 4
        g_idx = offs_k // GROUP_SIZE
        in_dtype = dy_ptr.dtype.element_ty

        acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
        for n_start in range(0, N, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            dy = tl.load(
                dy_ptr + offs_m[:, None] * stride_dym + offs_n[None, :],
                mask=mask_m[:, None] & mask_n[None, :],
                other=0.0,
            )
            qw_byte = tl.load(
                qw_ptr + offs_n[:, None] * stride_qwn + k_byte[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0,
                eviction_policy="evict_first",
            )
            q_val = ((qw_byte >> k_shift[None, :]) & 0xF).to(tl.int32) - 8
            scale = tl.load(
                s_ptr + offs_n[:, None] * stride_sn + g_idx[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            w = (q_val.to(tl.float32) * scale).to(in_dtype)
            acc += tl.dot(dy, w)

        tl.store(
            dx_ptr + offs_m[:, None] * stride_dxm + offs_k[None, :],
            acc,
            mask=mask_m[:, None] & mask_k[None, :],
        )

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    N, half_K = qweight.shape
    K = half_K * 2
    lo = (qweight & 0xF).to(torch.int32) - 8
    hi = ((qweight >> 4) & 0xF).to(torch.int32) - 8
    q = torch.stack([lo, hi], dim=-1).view(N, K // group_size, group_size)
    w = (q.float() * scales.float().unsqueeze(-1)).view(N, K).to(x.dtype)
    return F.linear(x, w)


def fused_w4a16_matmul_inference(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, qweight, scales, group_size)
    x_c = x.contiguous()
    qw_c = qweight.contiguous()
    s_c = scales.contiguous()
    orig_shape = x_c.shape
    x_2d = x_c.view(-1, orig_shape[-1])
    M, K = x_2d.shape
    N = qw_c.shape[0]
    out = torch.empty((M, N), device=x_c.device, dtype=x_c.dtype)
    if M <= 16:
        _w4a16_decode_fwd_kernel[lambda meta: (M, triton.cdiv(N, meta["BLOCK_N"]))](
            x_2d,
            qw_c,
            s_c,
            out,
            M,
            N,
            K,
            x_2d.stride(0),
            qw_c.stride(0),
            s_c.stride(0),
            out.stride(0),
            GROUP_SIZE=group_size,
        )
    else:
        _w4a16_fwd_kernel[lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))](
            x_2d,
            qw_c,
            s_c,
            out,
            M,
            N,
            K,
            x_2d.stride(0),
            qw_c.stride(0),
            s_c.stride(0),
            out.stride(0),
            GROUP_SIZE=group_size,
        )
    return out.view(*orig_shape[:-1], N)


class _FusedW4A16MatmulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, group_size: int):
        ctx.save_for_backward(qweight, scales)
        ctx.group_size = group_size
        return fused_w4a16_matmul_inference(x, qweight, scales, group_size)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        qweight, scales = ctx.saved_tensors
        dy_c = dy.contiguous()
        qw_c = qweight.contiguous()
        s_c = scales.contiguous()
        orig_shape = dy_c.shape
        dy_2d = dy_c.view(-1, orig_shape[-1])
        M, N = dy_2d.shape
        K = qw_c.shape[1] * 2
        dx = torch.empty((M, K), device=dy_c.device, dtype=dy_c.dtype)
        _w4a16_bwd_dx_kernel[lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(K, meta["BLOCK_K"]))](
            dy_2d,
            qw_c,
            s_c,
            dx,
            M,
            N,
            K,
            dy_2d.stride(0),
            qw_c.stride(0),
            s_c.stride(0),
            dx.stride(0),
            GROUP_SIZE=ctx.group_size,
        )
        return dx.view(*orig_shape[:-1], K), None, None, None


def fused_w4a16_matmul_training(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    if not HAS_TRITON or not x.is_cuda:
        return _pytorch_fallback(x, qweight, scales, group_size)
    return _FusedW4A16MatmulFn.apply(x, qweight, scales, group_size)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_w4a16_matmul", mutates_args=())
    def _compile_op(
        x: torch.Tensor,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        group_size: int,
    ) -> torch.Tensor:
        return fused_w4a16_matmul_inference(x, qweight, scales, group_size)

    @_compile_op.register_fake
    def _compile_op_fake(x, qweight, scales, group_size):
        return torch.empty((*x.shape[:-1], qweight.shape[0]), device=x.device, dtype=x.dtype)


def fused_w4a16_matmul_compile(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    if hasattr(torch.library, "custom_op"):
        return _compile_op(x, qweight, scales, group_size)
    return fused_w4a16_matmul_inference(x, qweight, scales, group_size)


fused_w4a16_matmul = fused_w4a16_matmul_inference
