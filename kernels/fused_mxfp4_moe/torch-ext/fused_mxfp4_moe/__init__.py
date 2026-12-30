import torch
import triton
import triton.language as tl


@triton.jit
def _decode_e2m1(nibble):
    """Branchless register decode of 4-bit E2M1 nibble to float32."""
    sign = (nibble >> 3) & 1
    mag = nibble & 7
    exp_bits = mag >> 1
    mant = (mag & 1).to(tl.float32)
    is_sub = exp_bits == 0
    # exp_bits: 0 -> 0.5*mant; 1 -> (1+0.5*mant)*1; 2 -> (1+0.5*mant)*2; 3 -> (1+0.5*mant)*4
    pow2 = tl.exp2((exp_bits - 1).to(tl.float32))
    val = tl.where(is_sub, mant * 0.5, (1.0 + mant * 0.5) * pow2)
    return tl.where(sign != 0, -val, val)


@triton.jit
def _decode_e8m0(scale_u8):
    """Decode E8M0 uint8 (bias 127) to float32 in 1 bit-shift + bitcast."""
    return (scale_u8.to(tl.uint32) << 23).to(tl.float32, bitcast=True)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=1),
    ],
    key=["N", "K"],
)
@triton.jit
def _mxfp4_moe_fwd_kernel(
    x_ptr,
    w_blocks_ptr,
    w_scales_ptr,
    offs_ptr,
    out_ptr,
    S,
    N,
    K,
    E,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wn,
    stride_wk,
    stride_se,
    stride_sn,
    stride_sk,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    Forward grouped MoE GEMM with on-the-fly MXFP4 (E2M1 + E8M0 block-32) dequantization.
    Y[start_e:end_e, :] = X[start_e:end_e, :] @ dequant(W[e])^T
    Grid: (num_n_tiles, max_m_tiles_per_expert, E)
    """
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    e = tl.program_id(2)

    end_m = tl.load(offs_ptr + e)
    start_m = tl.where(e == 0, 0, tl.load(offs_ptr + e - 1))
    num_tokens = end_m - start_m

    m_start = pid_m * BLOCK_M
    if m_start >= num_tokens:
        return

    offs_m = start_m + m_start + tl.arange(0, BLOCK_M)
    mask_m = offs_m < end_m
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    in_dtype = x_ptr.dtype.element_ty

    # BLOCK_K is a multiple of 32 (64 = 2 MXFP4 blocks of 32 = 32 packed bytes)
    HALF_BK: tl.constexpr = BLOCK_K // 2
    offs_kb = tl.arange(0, HALF_BK)

    for k0 in range(0, K, BLOCK_K):
        # Load X tile: even and odd K indices separately to match packed nibbles cleanly
        offs_k_even = k0 + offs_kb * 2
        offs_k_odd = offs_k_even + 1
        mask_k_even = offs_k_even < K
        mask_k_odd = offs_k_odd < K

        x_even = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k_even[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k_even[None, :],
            other=0.0,
        )
        x_odd = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k_odd[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k_odd[None, :],
            other=0.0,
        )

        # Load packed W bytes: (BLOCK_N, HALF_BK)
        kb_idx = (k0 // 2) + offs_kb
        mask_kb = kb_idx < (K // 2)
        packed = tl.load(
            w_blocks_ptr + e * stride_we + offs_n[:, None] * stride_wn + kb_idx[None, :] * stride_wk,
            mask=mask_n[:, None] & mask_kb[None, :],
            other=0,
        )

        # Load E8M0 scales: 1 scale per 32 elements = 1 per 16 bytes
        sg_idx = (k0 // 32) + (offs_kb // 16)
        mask_sg = sg_idx < (K // 32)
        scale_u8 = tl.load(
            w_scales_ptr + e * stride_se + offs_n[:, None] * stride_sn + sg_idx[None, :] * stride_sk,
            mask=mask_n[:, None] & mask_sg[None, :],
            other=127,
        )
        scale = _decode_e8m0(scale_u8)

        w_even = (_decode_e2m1(packed & 0x0F) * scale).to(in_dtype)
        w_odd = (_decode_e2m1(packed >> 4) * scale).to(in_dtype)

        # Accumulate X_even @ W_even^T + X_odd @ W_odd^T on Tensor Cores
        acc = tl.dot(x_even, tl.trans(w_even), acc)
        acc = tl.dot(x_odd, tl.trans(w_odd), acc)

    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc.to(in_dtype),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=1),
    ],
    key=["N", "K"],
)
@triton.jit
def _mxfp4_moe_bwd_dx_kernel(
    dy_ptr,
    w_blocks_ptr,
    w_scales_ptr,
    offs_ptr,
    dx_ptr,
    S,
    N,
    K,
    E,
    stride_dym,
    stride_dyn,
    stride_we,
    stride_wn,
    stride_wk,
    stride_se,
    stride_sn,
    stride_sk,
    stride_dxm,
    stride_dxk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    Backward dX grouped MoE GEMM with on-the-fly MXFP4 dequantization:
    dX[start_e:end_e, :] = dY[start_e:end_e, :] @ dequant(W[e])
    Never materializes (E, N, K) bf16 weights in HBM (4x VRAM savings).
    Grid: (num_k_tiles, max_m_tiles_per_expert, E)
    """
    pid_k = tl.program_id(0)
    pid_m = tl.program_id(1)
    e = tl.program_id(2)

    end_m = tl.load(offs_ptr + e)
    start_m = tl.where(e == 0, 0, tl.load(offs_ptr + e - 1))
    num_tokens = end_m - start_m

    m_start = pid_m * BLOCK_M
    if m_start >= num_tokens:
        return

    offs_m = start_m + m_start + tl.arange(0, BLOCK_M)
    mask_m = offs_m < end_m

    HALF_BK: tl.constexpr = BLOCK_K // 2
    offs_kb = tl.arange(0, HALF_BK)
    k0 = pid_k * BLOCK_K
    kb_idx = (k0 // 2) + offs_kb
    mask_kb = kb_idx < (K // 2)
    sg_idx = (k0 // 32) + (offs_kb // 16)
    mask_sg = sg_idx < (K // 32)

    acc_even = tl.zeros((BLOCK_M, HALF_BK), dtype=tl.float32)
    acc_odd = tl.zeros((BLOCK_M, HALF_BK), dtype=tl.float32)
    in_dtype = dy_ptr.dtype.element_ty

    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        dy_tile = tl.load(
            dy_ptr + offs_m[:, None] * stride_dym + offs_n[None, :] * stride_dyn,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        )

        packed = tl.load(
            w_blocks_ptr + e * stride_we + offs_n[:, None] * stride_wn + kb_idx[None, :] * stride_wk,
            mask=mask_n[:, None] & mask_kb[None, :],
            other=0,
        )
        scale_u8 = tl.load(
            w_scales_ptr + e * stride_se + offs_n[:, None] * stride_sn + sg_idx[None, :] * stride_sk,
            mask=mask_n[:, None] & mask_sg[None, :],
            other=127,
        )
        scale = _decode_e8m0(scale_u8)

        w_even = (_decode_e2m1(packed & 0x0F) * scale).to(in_dtype)
        w_odd = (_decode_e2m1(packed >> 4) * scale).to(in_dtype)

        acc_even = tl.dot(dy_tile, w_even, acc_even)
        acc_odd = tl.dot(dy_tile, w_odd, acc_odd)

    offs_k_even = k0 + offs_kb * 2
    offs_k_odd = offs_k_even + 1
    tl.store(
        dx_ptr + offs_m[:, None] * stride_dxm + offs_k_even[None, :] * stride_dxk,
        acc_even.to(in_dtype),
        mask=mask_m[:, None] & (offs_k_even[None, :] < K),
    )
    tl.store(
        dx_ptr + offs_m[:, None] * stride_dxm + offs_k_odd[None, :] * stride_dxk,
        acc_odd.to(in_dtype),
        mask=mask_m[:, None] & (offs_k_odd[None, :] < K),
    )


def _launch_fwd(x: torch.Tensor, w_blocks: torch.Tensor, w_scales: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    S, K = x.shape
    E, N, K_half = w_blocks.shape
    assert K == K_half * 2, f"K={K} must equal 2 * w_blocks.shape[2]={K_half * 2}"
    out = torch.empty((S, N), device=x.device, dtype=x.dtype)
    if S == 0:
        return out
    offs_i32 = offs.to(torch.int32).contiguous()
    # Upper bound on tokens per expert for grid launch (no CPU sync!)
    grid = lambda meta: (
        triton.cdiv(N, meta["BLOCK_N"]),
        triton.cdiv(S, meta["BLOCK_M"]),
        E,
    )
    _mxfp4_moe_fwd_kernel[grid](
        x, w_blocks, w_scales, offs_i32, out,
        S, N, K, E,
        x.stride(0), x.stride(1),
        w_blocks.stride(0), w_blocks.stride(1), w_blocks.stride(2),
        w_scales.stride(0), w_scales.stride(1), w_scales.stride(2),
        out.stride(0), out.stride(1),
    )
    return out


def _launch_bwd_dx(
    dy: torch.Tensor, w_blocks: torch.Tensor, w_scales: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    S, N = dy.shape
    E, _, K_half = w_blocks.shape
    K = K_half * 2
    dx = torch.empty((S, K), device=dy.device, dtype=dy.dtype)
    if S == 0:
        return dx
    offs_i32 = offs.to(torch.int32).contiguous()
    grid = lambda meta: (
        triton.cdiv(K, meta["BLOCK_K"]),
        triton.cdiv(S, meta["BLOCK_M"]),
        E,
    )
    _mxfp4_moe_bwd_dx_kernel[grid](
        dy, w_blocks, w_scales, offs_i32, dx,
        S, N, K, E,
        dy.stride(0), dy.stride(1),
        w_blocks.stride(0), w_blocks.stride(1), w_blocks.stride(2),
        w_scales.stride(0), w_scales.stride(1), w_scales.stride(2),
        dx.stride(0), dx.stride(1),
    )
    return dx


def fused_mxfp4_moe_inference(
    x: torch.Tensor,
    w_blocks: torch.Tensor,
    w_scales: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Mode.INFERENCE: Forward-only grouped MXFP4 MoE GEMM (no bf16 weight materialization)."""
    return _launch_fwd(x.contiguous(), w_blocks.contiguous(), w_scales.contiguous(), offs)


class _FusedMXFP4MoEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_blocks, w_scales, offs):
        x_c = x.contiguous()
        wb_c = w_blocks.contiguous()
        ws_c = w_scales.contiguous()
        ctx.save_for_backward(wb_c, ws_c, offs)
        return _launch_fwd(x_c, wb_c, ws_c, offs)

    @staticmethod
    def backward(ctx, grad_output):
        wb_c, ws_c, offs = ctx.saved_tensors
        dx = _launch_bwd_dx(grad_output.contiguous(), wb_c, ws_c, offs)
        return dx, None, None, None


def fused_mxfp4_moe_training(
    x: torch.Tensor,
    w_blocks: torch.Tensor,
    w_scales: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Mode.TRAINING: Forward + fused MXFP4 backward dX (4x VRAM savings, zero bf16 weight upcast)."""
    return _FusedMXFP4MoEFunction.apply(x, w_blocks, w_scales, offs)


@torch.library.custom_op("kernel_factory::fused_mxfp4_moe", mutates_args=())
def _fused_mxfp4_moe_op(
    x: torch.Tensor,
    w_blocks: torch.Tensor,
    w_scales: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    return _launch_fwd(x.contiguous(), w_blocks.contiguous(), w_scales.contiguous(), offs)


@_fused_mxfp4_moe_op.register_fake
def _fused_mxfp4_moe_fake(
    x: torch.Tensor,
    w_blocks: torch.Tensor,
    w_scales: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], w_blocks.shape[1]))


@torch.library.custom_op("kernel_factory::fused_mxfp4_moe_bwd_dx", mutates_args=())
def _fused_mxfp4_moe_bwd_dx_op(
    dy: torch.Tensor,
    w_blocks: torch.Tensor,
    w_scales: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    return _launch_bwd_dx(dy.contiguous(), w_blocks.contiguous(), w_scales.contiguous(), offs)


@_fused_mxfp4_moe_bwd_dx_op.register_fake
def _fused_mxfp4_moe_bwd_dx_fake(
    dy: torch.Tensor,
    w_blocks: torch.Tensor,
    w_scales: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    return dy.new_empty((dy.shape[0], w_blocks.shape[2] * 2))


def _setup_context(ctx, inputs, output):
    x, w_blocks, w_scales, offs = inputs
    ctx.save_for_backward(w_blocks, w_scales, offs)


def _backward(ctx, grad_output):
    w_blocks, w_scales, offs = ctx.saved_tensors
    dx = _fused_mxfp4_moe_bwd_dx_op(grad_output, w_blocks, w_scales, offs)
    return dx, None, None, None


_fused_mxfp4_moe_op.register_autograd(_backward, setup_context=_setup_context)


def fused_mxfp4_moe_compile(
    x: torch.Tensor,
    w_blocks: torch.Tensor,
    w_scales: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Mode.TORCH_COMPILE: fullgraph=True custom_op with fused MXFP4 backward."""
    return _fused_mxfp4_moe_op(x, w_blocks, w_scales, offs)


__all__ = [
    "fused_mxfp4_moe_inference",
    "fused_mxfp4_moe_training",
    "fused_mxfp4_moe_compile",
]
