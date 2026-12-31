import torch
import triton
import triton.language as tl


@triton.jit
def _gated_route_transpose_fwd_kernel(
    bundled_ptr,
    vis_ptr,
    left_ptr,
    right_ptr,
    B,
    N,
    D,
    BLOCK_D: tl.constexpr,
):
    """
    Fused gated routing + visibility mask + layout transpose:
      bundled: (B, N, N, 4*D) -> [left_sig, right_sig, left_gate, right_gate]
      vis:     (B, N, N)
      left:    (B*D, N, N)
      right:   (B*D, N, N)
    Eliminates intermediate (B, N, N, 2*D) routed tensor and separate transpose copies.
    """
    pid = tl.program_id(0)
    nn = N * N
    b = pid // nn
    ij = pid % nn

    vis = tl.load(vis_ptr + b * nn + ij).to(tl.float32)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    base = (b * nn + ij) * (4 * D)
    in_dtype = bundled_ptr.dtype.element_ty

    l_sig = tl.load(bundled_ptr + base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    r_sig = tl.load(bundled_ptr + base + D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    l_gate = tl.load(bundled_ptr + base + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    r_gate = tl.load(bundled_ptr + base + 3 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

    l_val = (l_sig * tl.sigmoid(l_gate) * vis).to(in_dtype)
    r_val = (r_sig * tl.sigmoid(r_gate) * vis).to(in_dtype)

    out_ptrs = (b * D + offs_d) * nn + ij
    tl.store(left_ptr + out_ptrs, l_val, mask=mask_d)
    tl.store(right_ptr + out_ptrs, r_val, mask=mask_d)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32}, num_warps=4, num_stages=1),
    ],
    key=["N", "OUTGOING"],
)
@triton.jit
def _trimul_contract_fwd_kernel(
    left_ptr,
    right_ptr,
    out_ptr,
    B,
    N,
    D,
    OUTGOING: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    Fused O(N^3) triangular contraction writing directly to (B, N, N, D):
      OUTGOING=True:  out[b, i, j, d] = sum_k left[b*D+d, i, k] * right[b*D+d, j, k]
      OUTGOING=False: out[b, i, j, d] = sum_k left[b*D+d, k, i] * right[b*D+d, k, j]
    Grid: (cdiv(N, BLOCK_M) * cdiv(N, BLOCK_N), B * D)
    """
    pid_mn = tl.program_id(0)
    pid_bd = tl.program_id(1)

    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    b = pid_bd // D
    d = pid_bd % D
    nn = N * N
    base_lr = pid_bd * nn

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < N
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    in_dtype = left_ptr.dtype.element_ty

    for k0 in range(0, N, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < N
        if OUTGOING:
            # left[i, k] @ right[j, k]^T
            a = tl.load(
                left_ptr + base_lr + offs_m[:, None] * N + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            b_tile = tl.load(
                right_ptr + base_lr + offs_n[None, :] * N + offs_k[:, None],
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
        else:
            # left[k, i]^T @ right[k, j]
            a = tl.load(
                left_ptr + base_lr + offs_k[None, :] * N + offs_m[:, None],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            b_tile = tl.load(
                right_ptr + base_lr + offs_k[:, None] * N + offs_n[None, :],
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
        acc = tl.dot(a.to(in_dtype), b_tile.to(in_dtype), acc)

    # Store directly to (B, N, N, D) -> offset = ((b * N + i) * N + j) * D + d
    out_ptrs = ((b * N + offs_m[:, None]) * N + offs_n[None, :]) * D + d
    tl.store(out_ptr + out_ptrs, acc.to(in_dtype), mask=mask_m[:, None] & mask_n[None, :])


def _launch_trimul_fwd(bundled: torch.Tensor, visibility: torch.Tensor, outgoing: bool) -> torch.Tensor:
    B, N, _, D4 = bundled.shape
    D = D4 // 4
    left = torch.empty((B * D, N, N), device=bundled.device, dtype=bundled.dtype)
    right = torch.empty((B * D, N, N), device=bundled.device, dtype=bundled.dtype)
    BLOCK_D = triton.next_power_of_2(D)
    _gated_route_transpose_fwd_kernel[(B * N * N,)](
        bundled.contiguous(), visibility.contiguous(), left, right, B, N, D, BLOCK_D=BLOCK_D
    )
    out = torch.empty((B, N, N, D), device=bundled.device, dtype=bundled.dtype)
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]), B * D)
    _trimul_contract_fwd_kernel[grid](left, right, out, B, N, D, OUTGOING=outgoing)
    return out


class _EsmFold2TrimulCoreFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bundled: torch.Tensor, visibility: torch.Tensor, outgoing: bool):
        B, N, _, D4 = bundled.shape
        D = D4 // 4
        b_c = bundled.contiguous()
        v_c = visibility.contiguous()
        left = torch.empty((B * D, N, N), device=bundled.device, dtype=bundled.dtype)
        right = torch.empty((B * D, N, N), device=bundled.device, dtype=bundled.dtype)
        BLOCK_D = triton.next_power_of_2(D)
        _gated_route_transpose_fwd_kernel[(B * N * N,)](b_c, v_c, left, right, B, N, D, BLOCK_D=BLOCK_D)
        out = torch.empty((B, N, N, D), device=bundled.device, dtype=bundled.dtype)
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]), B * D)
        _trimul_contract_fwd_kernel[grid](left, right, out, B, N, D, OUTGOING=outgoing)
        ctx.save_for_backward(b_c, v_c, left, right)
        ctx.outgoing = outgoing
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        b_c, v_c, left, right = ctx.saved_tensors
        B, N, _, D4 = b_c.shape
        D = D4 // 4
        # grad_output: (B, N, N, D) -> (B*D, N, N)
        go = grad_output.permute(0, 3, 1, 2).reshape(B * D, N, N).contiguous()
        if ctx.outgoing:
            # out = left @ right^T  =>  d_left = go @ right,  d_right = go^T @ left
            d_left = torch.bmm(go, right)
            d_right = torch.bmm(go.transpose(1, 2), left)
        else:
            # out = left^T @ right  =>  d_left = right @ go^T, d_right = left @ go
            d_left = torch.bmm(right, go.transpose(1, 2))
            d_right = torch.bmm(left, go)

        # Reshape back to (B, N, N, D)
        d_left = d_left.view(B, D, N, N).permute(0, 2, 3, 1)
        d_right = d_right.view(B, D, N, N).permute(0, 2, 3, 1)
        d_routed = torch.cat([d_left, d_right], dim=-1)  # (B, N, N, 2D)

        sig, gate_logits = b_c.split(2 * D, dim=-1)
        gate = torch.sigmoid(gate_logits.float()).to(b_c.dtype)
        vis = v_c.unsqueeze(-1).to(b_c.dtype)
        d_routed_vis = d_routed * vis
        d_sig = d_routed_vis * gate
        d_gate_logits = d_routed_vis * sig * gate * (1.0 - gate)
        d_bundled = torch.cat([d_sig, d_gate_logits], dim=-1)
        return d_bundled, None, None


def esmfold2_trimul_core_inference(bundled: torch.Tensor, visibility: torch.Tensor, outgoing: bool = True) -> torch.Tensor:
    return _launch_trimul_fwd(bundled, visibility, outgoing)


def esmfold2_trimul_core_training(bundled: torch.Tensor, visibility: torch.Tensor, outgoing: bool = True) -> torch.Tensor:
    return _EsmFold2TrimulCoreFunction.apply(bundled, visibility, outgoing)


@torch.library.custom_op("kernel_factory::esmfold2_trimul_core", mutates_args=())
def _esmfold2_trimul_core_op(bundled: torch.Tensor, visibility: torch.Tensor, outgoing: bool) -> torch.Tensor:
    return _launch_trimul_fwd(bundled, visibility, outgoing)


@_esmfold2_trimul_core_op.register_fake
def _esmfold2_trimul_core_fake(bundled: torch.Tensor, visibility: torch.Tensor, outgoing: bool) -> torch.Tensor:
    B, N, _, D4 = bundled.shape
    return bundled.new_empty((B, N, N, D4 // 4))


def esmfold2_trimul_core_compile(bundled: torch.Tensor, visibility: torch.Tensor, outgoing: bool = True) -> torch.Tensor:
    return _esmfold2_trimul_core_op(bundled, visibility, outgoing)


__all__ = [
    "esmfold2_trimul_core_inference",
    "esmfold2_trimul_core_training",
    "esmfold2_trimul_core_compile",
]
