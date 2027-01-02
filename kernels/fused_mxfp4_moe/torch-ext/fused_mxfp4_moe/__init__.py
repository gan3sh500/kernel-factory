import torch
import triton
import triton.language as tl


@triton.jit
def _decode_e2m1(nibble, out_dtype: tl.constexpr = tl.float32):
    """Bit-exact pure-integer decode of 4-bit E2M1 nibble (zero SFU)."""
    u = nibble.to(tl.uint32)
    mag = u & 7
    if out_dtype == tl.bfloat16:
        sign = (u & 8) << 12
        # mag: 0 -> 0.0 (0x0000), 1 -> 0.5 (0x3F00), 2..7 -> 0x3F00 + (mag << 6)
        mag_bits = tl.where(mag <= 1, tl.where(mag == 0, 0, 0x3F00), 0x3F00 + (mag << 6))
        return (sign | mag_bits).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    else:
        sign = (u & 8) << 28
        # mag: 0 -> 0.0 (0x00000000), 1 -> 0.5 (0x3F000000), 2..7 -> 0x3F000000 + (mag << 22)
        mag_bits = tl.where(mag <= 1, tl.where(mag == 0, 0, 0x3F000000), 0x3F000000 + (mag << 22))
        return (sign | mag_bits).to(tl.uint32).to(tl.float32, bitcast=True)


@triton.jit
def _decode_e8m0(scale_u8, out_dtype: tl.constexpr = tl.float32):
    """Bit-exact decode of E8M0 uint8 (bias 127) to bf16 or fp32."""
    s = scale_u8.to(tl.uint32)
    if out_dtype == tl.bfloat16:
        return tl.where(s == 0, 0x0040, s << 7).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    else:
        return tl.where(s == 0, 0x00400000, s << 23).to(tl.uint32).to(tl.float32, bitcast=True)


def _avg_m_bucket(S: int, E: int) -> int:
    avg_m = max(1, (S + E - 1) // E)
    if avg_m <= 16:
        return 16
    if avg_m <= 32:
        return 32
    if avg_m <= 64:
        return 64
    return 128


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=1),
    ],
    key=["N", "K", "avg_m_bucket"],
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
    avg_m_bucket,
    stride_xm,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    Forward grouped MoE GEMM with on-the-fly MXFP4 (E2M1 + E8M0 block-32) dequantization.
    Y[start_e:end_e, :] = X[start_e:end_e, :] @ dequant(W[e])^T
    Compact 2D grid: (cdiv(N, BLOCK_N), S // BLOCK_M + E) — eliminates empty CTAs without CPU sync.
    All inner strides are compile-time 1 (inputs made contiguous in launcher) for 128-bit vector loads.
    """
    pid_n = tl.program_id(0)
    pid_tile = tl.program_id(1)

    zero_i32 = pid_tile * 0
    tile_acc = zero_i32
    prev_end = zero_i32
    found_e = zero_i32 - 1
    found_start = zero_i32
    found_end = zero_i32
    found_m_start = zero_i32
    for e_idx in range(0, E):
        end_m = tl.load(offs_ptr + e_idx)
        num_tokens = end_m - prev_end
        n_tiles = (num_tokens + BLOCK_M - 1) // BLOCK_M
        is_hit = (found_e < 0) & (pid_tile < tile_acc + n_tiles)
        found_e = tl.where(is_hit, e_idx, found_e)
        found_start = tl.where(is_hit, prev_end, found_start)
        found_end = tl.where(is_hit, end_m, found_end)
        found_m_start = tl.where(is_hit, (pid_tile - tile_acc) * BLOCK_M, found_m_start)
        tile_acc = tile_acc + n_tiles
        prev_end = end_m

    if found_e < 0:
        return

    e_i64 = found_e.to(tl.int64)
    offs_m = found_start + found_m_start + tl.arange(0, BLOCK_M)
    mask_m = offs_m < found_end
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    in_dtype = x_ptr.dtype.element_ty

    # BLOCK_K is a multiple of 32 (64 or 128)
    HALF_BK: tl.constexpr = BLOCK_K // 2
    NUM_SG: tl.constexpr = BLOCK_K // 32
    offs_k = tl.arange(0, BLOCK_K)
    offs_kb = tl.arange(0, HALF_BK)
    offs_sg = tl.arange(0, NUM_SG)

    x_row_ptrs = x_ptr + offs_m[:, None] * stride_xm
    w_row_ptrs = w_blocks_ptr + e_i64 * stride_we + offs_n[:, None] * stride_wn
    s_row_ptrs = w_scales_ptr + e_i64 * stride_se + offs_n[:, None] * stride_sn

    for k0 in range(0, K, BLOCK_K):
        # 1. Contiguous 128-bit vectorized load of X (keep hot in L2 across N tiles)
        k_idx = k0 + offs_k
        x = tl.load(
            x_row_ptrs + k_idx[None, :],
            mask=mask_m[:, None] & (k_idx[None, :] < K),
            other=0.0,
            eviction_policy="evict_last",
        )

        # 2. Stream packed W bytes: (BLOCK_N, HALF_BK)
        kb_idx = (k0 // 2) + offs_kb
        packed = tl.load(
            w_row_ptrs + kb_idx[None, :],
            mask=mask_n[:, None] & (kb_idx[None, :] < (K // 2)),
            other=0,
            eviction_policy="evict_first",
        )

        # 3. Load 1 E8M0 scale per 32 elements: (BLOCK_N, NUM_SG) — 16x fewer loads than per-byte
        sg_idx = (k0 // 32) + offs_sg
        scale_u8 = tl.load(
            s_row_ptrs + sg_idx[None, :],
            mask=mask_n[:, None] & (sg_idx[None, :] < (K // 32)),
            other=127,
            eviction_policy="evict_first",
        )
        scale = _decode_e8m0(scale_u8, in_dtype)
        scale_half = tl.broadcast_to(scale[:, :, None], (BLOCK_N, NUM_SG, 16)).reshape(BLOCK_N, HALF_BK)

        # 4. Bit-exact integer E2M1 decode (zero SFU) + register interleave
        p = packed.to(tl.uint32)
        w_even = (_decode_e2m1(p & 0x0F, in_dtype) * scale_half).to(in_dtype)
        w_odd = (_decode_e2m1(p >> 4, in_dtype) * scale_half).to(in_dtype)
        w = tl.interleave(w_even, w_odd)

        # 5. Single full-K Tensor Core GEMM
        acc = tl.dot(x, tl.trans(w), acc)

    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
        acc.to(in_dtype),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 256}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=1),
    ],
    key=["N", "K", "avg_m_bucket"],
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
    avg_m_bucket,
    stride_dym,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    stride_dxm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    Backward dX grouped MoE GEMM with on-the-fly MXFP4 dequantization:
    dX[start_e:end_e, :] = dY[start_e:end_e, :] @ dequant(W[e])
    Never materializes (E, N, K) bf16 weights in HBM (4x VRAM savings).
    Compact 2D grid: (cdiv(K, BLOCK_K), S // BLOCK_M + E).
    """
    pid_k = tl.program_id(0)
    pid_tile = tl.program_id(1)

    zero_i32 = pid_tile * 0
    tile_acc = zero_i32
    prev_end = zero_i32
    found_e = zero_i32 - 1
    found_start = zero_i32
    found_end = zero_i32
    found_m_start = zero_i32
    for e_idx in range(0, E):
        end_m = tl.load(offs_ptr + e_idx)
        num_tokens = end_m - prev_end
        n_tiles = (num_tokens + BLOCK_M - 1) // BLOCK_M
        is_hit = (found_e < 0) & (pid_tile < tile_acc + n_tiles)
        found_e = tl.where(is_hit, e_idx, found_e)
        found_start = tl.where(is_hit, prev_end, found_start)
        found_end = tl.where(is_hit, end_m, found_end)
        found_m_start = tl.where(is_hit, (pid_tile - tile_acc) * BLOCK_M, found_m_start)
        tile_acc = tile_acc + n_tiles
        prev_end = end_m

    if found_e < 0:
        return

    e_i64 = found_e.to(tl.int64)
    offs_m = found_start + found_m_start + tl.arange(0, BLOCK_M)
    mask_m = offs_m < found_end

    HALF_BK: tl.constexpr = BLOCK_K // 2
    NUM_SG: tl.constexpr = BLOCK_K // 32
    k0 = pid_k * BLOCK_K
    offs_k = k0 + tl.arange(0, BLOCK_K)
    kb_idx = (k0 // 2) + tl.arange(0, HALF_BK)
    mask_kb = kb_idx < (K // 2)
    sg_idx = (k0 // 32) + tl.arange(0, NUM_SG)
    mask_sg = sg_idx < (K // 32)

    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    in_dtype = dy_ptr.dtype.element_ty

    dy_row_ptrs = dy_ptr + offs_m[:, None] * stride_dym
    w_base = w_blocks_ptr + e_i64 * stride_we + kb_idx[None, :]
    s_base = w_scales_ptr + e_i64 * stride_se + sg_idx[None, :]

    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        dy_tile = tl.load(
            dy_row_ptrs + offs_n[None, :],
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
            eviction_policy="evict_last",
        )

        packed = tl.load(
            w_base + offs_n[:, None] * stride_wn,
            mask=mask_n[:, None] & mask_kb[None, :],
            other=0,
            eviction_policy="evict_first",
        )
        scale_u8 = tl.load(
            s_base + offs_n[:, None] * stride_sn,
            mask=mask_n[:, None] & mask_sg[None, :],
            other=127,
            eviction_policy="evict_first",
        )
        scale = _decode_e8m0(scale_u8, in_dtype)
        scale_half = tl.broadcast_to(scale[:, :, None], (BLOCK_N, NUM_SG, 16)).reshape(BLOCK_N, HALF_BK)

        p = packed.to(tl.uint32)
        w_even = (_decode_e2m1(p & 0x0F, in_dtype) * scale_half).to(in_dtype)
        w_odd = (_decode_e2m1(p >> 4, in_dtype) * scale_half).to(in_dtype)
        w = tl.interleave(w_even, w_odd)

        acc = tl.dot(dy_tile, w, acc)

    tl.store(
        dx_ptr + offs_m[:, None] * stride_dxm + offs_k[None, :],
        acc.to(in_dtype),
        mask=mask_m[:, None] & (offs_k[None, :] < K),
    )


def _launch_fwd(x: torch.Tensor, w_blocks: torch.Tensor, w_scales: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    w_blocks = w_blocks.contiguous()
    w_scales = w_scales.contiguous()
    S, K = x.shape
    E, N, K_half = w_blocks.shape
    assert K == K_half * 2, f"K={K} must equal 2 * w_blocks.shape[2]={K_half * 2}"
    out = torch.empty((S, N), device=x.device, dtype=x.dtype)
    if S == 0 or E == 0:
        return out
    offs_i32 = offs.to(torch.int32).contiguous()
    avg_m_bucket = _avg_m_bucket(S, E)
    grid = lambda meta: (
        triton.cdiv(N, meta["BLOCK_N"]),
        S // meta["BLOCK_M"] + E,
    )
    _mxfp4_moe_fwd_kernel[grid](
        x, w_blocks, w_scales, offs_i32, out,
        S, N, K, E, avg_m_bucket,
        x.stride(0),
        w_blocks.stride(0), w_blocks.stride(1),
        w_scales.stride(0), w_scales.stride(1),
        out.stride(0),
    )
    return out


def _launch_bwd_dx(
    dy: torch.Tensor, w_blocks: torch.Tensor, w_scales: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    dy = dy.contiguous()
    w_blocks = w_blocks.contiguous()
    w_scales = w_scales.contiguous()
    S, N = dy.shape
    E, _, K_half = w_blocks.shape
    K = K_half * 2
    dx = torch.empty((S, K), device=dy.device, dtype=dy.dtype)
    if S == 0 or E == 0:
        return dx
    offs_i32 = offs.to(torch.int32).contiguous()
    avg_m_bucket = _avg_m_bucket(S, E)
    grid = lambda meta: (
        triton.cdiv(K, meta["BLOCK_K"]),
        S // meta["BLOCK_M"] + E,
    )
    _mxfp4_moe_bwd_dx_kernel[grid](
        dy, w_blocks, w_scales, offs_i32, dx,
        S, N, K, E, avg_m_bucket,
        dy.stride(0),
        w_blocks.stride(0), w_blocks.stride(1),
        w_scales.stride(0), w_scales.stride(1),
        dx.stride(0),
    )
    return dx


def fused_mxfp4_moe_inference(
    x: torch.Tensor,
    w_blocks: torch.Tensor,
    w_scales: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Mode.INFERENCE: Forward-only grouped MXFP4 MoE GEMM (no bf16 weight materialization)."""
    return _launch_fwd(x, w_blocks, w_scales, offs)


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
        dx = _launch_bwd_dx(grad_output, wb_c, ws_c, offs)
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
    return _launch_fwd(x, w_blocks, w_scales, offs)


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
    return _launch_bwd_dx(dy, w_blocks, w_scales, offs)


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
