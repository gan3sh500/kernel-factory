"""Fused Triton LoRA Residual Add (base_out + scaling * h @ B^T) for PEFT / TRL / Diffusers - 3 Modes."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "GROUP_M": 4}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "GROUP_M": 8}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
        ],
        key=["M", "N", "R"],
        restore_value=["out_ptr"],
    )
    @triton.jit
    def _lora_add_fwd_kernel(
        base_ptr,
        h_ptr,
        b_ptr,
        out_ptr,
        M,
        N,
        R,
        stride_bm,
        stride_hm,
        stride_bn,
        stride_om,
        scaling,
        BLOCK_R: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        # L2-swizzled 1D block ordering
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_r = tl.arange(0, BLOCK_R)
        mask_m = offs_m < M
        mask_n = offs_n < N
        mask_r = offs_r < R

        h = tl.load(
            h_ptr + offs_m[:, None] * stride_hm + offs_r[None, :],
            mask=mask_m[:, None] & mask_r[None, :],
            other=0.0,
        )
        b_t = tl.load(
            b_ptr + offs_n[None, :] * stride_bn + offs_r[:, None],
            mask=mask_n[None, :] & mask_r[:, None],
            other=0.0,
        )
        base = tl.load(
            base_ptr + offs_m[:, None] * stride_bm + offs_n[None, :],
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)

        lora = tl.dot(h, b_t)
        out = base + scaling * lora
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
            out,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(base_out: torch.Tensor, h: torch.Tensor, lora_B: torch.Tensor, scaling: float = 2.0) -> torch.Tensor:
    return (base_out.float() + scaling * F.linear(h.float(), lora_B.float())).to(base_out.dtype)


def fused_lora_add_inference(
    base_out: torch.Tensor,
    h: torch.Tensor,
    lora_B: torch.Tensor,
    scaling: float = 2.0,
    inplace: bool = False,
) -> torch.Tensor:
    if not HAS_TRITON or not base_out.is_cuda:
        return _pytorch_fallback(base_out, h, lora_B, scaling)
    base_c = base_out if (inplace and base_out.is_contiguous()) else base_out.contiguous()
    h_c, b_c = h.contiguous(), lora_B.contiguous()
    orig_shape = base_c.shape
    N = orig_shape[-1]
    R = h_c.shape[-1]
    base_2d = base_c.view(-1, N)
    h_2d = h_c.view(-1, R)
    M = base_2d.shape[0]
    out = base_2d if inplace else torch.empty_like(base_2d)
    block_r = max(16, triton.next_power_of_2(R))
    _lora_add_fwd_kernel[lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)](
        base_2d,
        h_2d,
        b_c,
        out,
        M,
        N,
        R,
        base_2d.stride(0),
        h_2d.stride(0),
        b_c.stride(0),
        out.stride(0),
        scaling,
        BLOCK_R=block_r,
    )
    return out.view(orig_shape)


class _FusedLoRAAddFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base_out: torch.Tensor, h: torch.Tensor, lora_B: torch.Tensor, scaling: float):
        ctx.save_for_backward(h, lora_B)
        ctx.scaling = scaling
        return fused_lora_add_inference(base_out, h, lora_B, scaling)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        h, lora_B = ctx.saved_tensors
        s = ctx.scaling
        N = dy.shape[-1]
        R = h.shape[-1]
        dy_2d = dy.contiguous().view(-1, N)
        h_2d = h.contiguous().view(-1, R)
        # d_base = dy (zero-copy!), dh = s * dy @ B, dB = s * dy^T @ h (cuBLAS Tensor Cores)
        dh = (torch.matmul(dy_2d, lora_B) * s).view(h.shape)
        dB = torch.matmul(dy_2d.transpose(0, 1), h_2d) * s
        return dy, dh, dB, None


def fused_lora_add_training(
    base_out: torch.Tensor,
    h: torch.Tensor,
    lora_B: torch.Tensor,
    scaling: float = 2.0,
) -> torch.Tensor:
    if not HAS_TRITON or not base_out.is_cuda:
        return _pytorch_fallback(base_out, h, lora_B, scaling)
    return _FusedLoRAAddFn.apply(base_out, h, lora_B, scaling)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_lora_add", mutates_args=())
    def _compile_op(
        base_out: torch.Tensor,
        h: torch.Tensor,
        lora_B: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        return fused_lora_add_inference(base_out, h, lora_B, scaling)

    @_compile_op.register_fake
    def _compile_op_fake(base_out, h, lora_B, scaling):
        return torch.empty_like(base_out)


def fused_lora_add_compile(
    base_out: torch.Tensor,
    h: torch.Tensor,
    lora_B: torch.Tensor,
    scaling: float = 2.0,
) -> torch.Tensor:
    if hasattr(torch.library, "custom_op"):
        return _compile_op(base_out, h, lora_B, scaling)
    return fused_lora_add_inference(base_out, h, lora_B, scaling)


fused_lora_add = fused_lora_add_inference
