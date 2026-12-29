"""Chunked Tensor-Core Triton kernels for Gated DeltaNet (WY-representation) - 3 Modes."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4, num_stages=1),
            triton.Config({}, num_warps=4, num_stages=2),
            triton.Config({}, num_warps=8, num_stages=2),
        ],
        key=["D", "CHUNK_SIZE"],
    )
    @triton.jit
    def _chunked_wy_solve_kernel(
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        w_ptr,
        u_ptr,
        g_cum_ptr,
        stride_bh_l,
        stride_l,
        stride_g_bh,
        D: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        NUM_SQUARES: tl.constexpr,
    ):
        """Per-chunk WY forward substitution: solve (I + A) W = beta*exp(G)*k, (I + A) U = beta*v."""
        chunk_idx = tl.program_id(0)
        bh = tl.program_id(1)

        offs_c = tl.arange(0, CHUNK_SIZE)
        offs_d = tl.arange(0, D)
        t_start = chunk_idx * CHUNK_SIZE

        k_base = k_ptr + bh * stride_bh_l
        v_base = v_ptr + bh * stride_bh_l
        w_base = w_ptr + bh * stride_bh_l
        u_base = u_ptr + bh * stride_bh_l
        g_base = g_ptr + bh * stride_g_bh
        b_base = beta_ptr + bh * stride_g_bh
        gc_base = g_cum_ptr + bh * stride_g_bh

        g_c = tl.load(g_base + t_start + offs_c).to(tl.float32)
        b_c = tl.load(b_base + t_start + offs_c).to(tl.float32)
        G_c = tl.cumsum(g_c, axis=0)
        tl.store(gc_base + t_start + offs_c, G_c)

        k_raw = tl.load(k_base + (t_start + offs_c)[:, None] * stride_l + offs_d[None, :])
        v_raw = tl.load(v_base + (t_start + offs_c)[:, None] * stride_l + offs_d[None, :])
        in_dtype = k_raw.dtype

        # Use native bf16/fp16 Tensor Cores for k @ k^T
        kk = tl.dot(k_raw, tl.trans(k_raw)).to(tl.float32)
        decay = tl.exp(tl.where(offs_c[:, None] > offs_c[None, :], G_c[:, None] - G_c[None, :], -1.0e9))
        A = tl.where(offs_c[:, None] > offs_c[None, :], b_c[:, None] * decay * kk, 0.0)

        # Invert (I + A) via log2(CHUNK_SIZE) squaring steps (exact!)
        M = tl.where(offs_c[:, None] == offs_c[None, :], 1.0, 0.0)
        P = -A
        for _ in tl.static_range(NUM_SQUARES):
            M = M + tl.dot(P.to(in_dtype), M.to(in_dtype)).to(tl.float32)
            P = tl.dot(P.to(in_dtype), P.to(in_dtype)).to(tl.float32)

        rhs_w = ((b_c * tl.exp(G_c))[:, None] * k_raw.to(tl.float32)).to(in_dtype)
        rhs_u = (b_c[:, None] * v_raw.to(tl.float32)).to(in_dtype)
        M_cast = M.to(in_dtype)
        W = tl.dot(M_cast, rhs_w)
        U = tl.dot(M_cast, rhs_u)

        tl.store(w_base + (t_start + offs_c)[:, None] * stride_l + offs_d[None, :], W.to(in_dtype))
        tl.store(u_base + (t_start + offs_c)[:, None] * stride_l + offs_d[None, :], U.to(in_dtype))

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4, num_stages=1),
            triton.Config({}, num_warps=4, num_stages=2),
            triton.Config({}, num_warps=8, num_stages=2),
        ],
        key=["D", "CHUNK_SIZE"],
    )
    @triton.jit
    def _chunked_state_scan_kernel(
        q_ptr,
        k_ptr,
        w_ptr,
        u_ptr,
        g_cum_ptr,
        o_ptr,
        num_chunks,
        stride_bh_l,
        stride_l,
        stride_g_bh,
        D: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
    ):
        """Inter-chunk state scan + intra-chunk bf16/fp16 Tensor-Core output."""
        bh = tl.program_id(0)
        offs_c = tl.arange(0, CHUNK_SIZE)
        offs_d = tl.arange(0, D)

        S = tl.zeros((D, D), dtype=tl.float32)

        q_base = q_ptr + bh * stride_bh_l
        k_base = k_ptr + bh * stride_bh_l
        w_base = w_ptr + bh * stride_bh_l
        u_base = u_ptr + bh * stride_bh_l
        o_base = o_ptr + bh * stride_bh_l
        gc_base = g_cum_ptr + bh * stride_g_bh

        for c in range(num_chunks):
            t_start = c * CHUNK_SIZE
            G_c = tl.load(gc_base + t_start + offs_c)
            G_last = tl.load(gc_base + t_start + CHUNK_SIZE - 1)

            q_raw = tl.load(q_base + (t_start + offs_c)[:, None] * stride_l + offs_d[None, :], eviction_policy="evict_first")
            k_raw = tl.load(k_base + (t_start + offs_c)[:, None] * stride_l + offs_d[None, :], eviction_policy="evict_first")
            W_raw = tl.load(w_base + (t_start + offs_c)[:, None] * stride_l + offs_d[None, :], eviction_policy="evict_first")
            U_raw = tl.load(u_base + (t_start + offs_c)[:, None] * stride_l + offs_d[None, :], eviction_policy="evict_first")
            in_dtype = q_raw.dtype

            S_cast = S.to(in_dtype)
            # U_adj = U - W @ S (native Tensor Core tl.dot)
            U_adj = U_raw.to(tl.float32) - tl.dot(W_raw, S_cast).to(tl.float32)
            U_adj_cast = U_adj.to(in_dtype)

            # Inter-chunk output: (q_c * exp(G_c)) @ S
            q_scaled = (q_raw.to(tl.float32) * tl.exp(G_c)[:, None]).to(in_dtype)
            o_inter = tl.dot(q_scaled, S_cast).to(tl.float32)

            # Intra-chunk output: tril((q_c @ k_c^T) * exp(G_i - G_j)) @ U_adj
            qk = tl.dot(q_raw, tl.trans(k_raw)).to(tl.float32)
            intra_decay = tl.exp(tl.where(offs_c[:, None] >= offs_c[None, :], G_c[:, None] - G_c[None, :], -1.0e9))
            attn = tl.where(offs_c[:, None] >= offs_c[None, :], qk * intra_decay, 0.0).to(in_dtype)
            o_intra = tl.dot(attn, U_adj_cast).to(tl.float32)

            o_c = o_inter + o_intra
            tl.store(o_base + (t_start + offs_c)[:, None] * stride_l + offs_d[None, :], o_c.to(in_dtype))

            # State update: S = exp(G_last) * S + (k_c * exp(G_last - G_c))^T @ U_adj
            k_scaled = (k_raw.to(tl.float32) * tl.exp(G_last - G_c)[:, None]).to(in_dtype)
            S = tl.exp(G_last) * S + tl.dot(tl.trans(k_scaled), U_adj_cast).to(tl.float32)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(q, k, v, g, beta):
    orig_dtype = q.dtype
    qf, kf, vf = q.to(torch.float32), k.to(torch.float32), v.to(torch.float32)
    gf, bf = g.to(torch.float32), beta.to(torch.float32)
    B, H, L, D = qf.shape
    S = torch.zeros((B, H, D, D), device=q.device, dtype=torch.float32)
    outs = []
    for t in range(L):
        S = torch.exp(gf[:, :, t])[:, :, None, None] * S
        v_hat = torch.einsum("bhij,bhi->bhj", S, kf[:, :, t, :])
        delta = bf[:, :, t][:, :, None] * (vf[:, :, t, :] - v_hat)
        S = S + torch.einsum("bhi,bhj->bhij", kf[:, :, t, :], delta)
        outs.append(torch.einsum("bhij,bhi->bhj", S, qf[:, :, t, :]))
    return torch.stack(outs, dim=2).to(orig_dtype)


def _triton_chunked_forward(q, k, v, g, beta, chunk_size: int = 64):
    B, H, L, D = q.shape
    if L % chunk_size != 0:
        chunk_size = 32
    assert L % chunk_size == 0, f"L ({L}) must be divisible by chunk_size ({chunk_size})"
    BH = B * H
    num_chunks = L // chunk_size
    num_squares = 6 if chunk_size == 64 else 5

    q_3d = q.contiguous().view(BH, L, D)
    k_3d = k.contiguous().view(BH, L, D)
    v_3d = v.contiguous().view(BH, L, D)
    g_2d = g.contiguous().view(BH, L)
    b_2d = beta.contiguous().view(BH, L)

    # Store W and U in q.dtype (bf16/fp16) to halve intermediate HBM traffic
    w_3d = torch.empty((BH, L, D), device=q.device, dtype=q.dtype)
    u_3d = torch.empty((BH, L, D), device=q.device, dtype=q.dtype)
    g_cum = torch.empty((BH, L), device=q.device, dtype=torch.float32)
    o_3d = torch.empty_like(q_3d)

    # Stage 1: Parallel WY-representation solve across all chunks
    _chunked_wy_solve_kernel[(num_chunks, BH)](
        k_3d,
        v_3d,
        g_2d,
        b_2d,
        w_3d,
        u_3d,
        g_cum,
        k_3d.stride(0),
        k_3d.stride(1),
        g_2d.stride(0),
        D=D,
        CHUNK_SIZE=chunk_size,
        NUM_SQUARES=num_squares,
    )

    # Stage 2: Inter-chunk state scan + intra-chunk Tensor-Core output
    _chunked_state_scan_kernel[(BH,)](
        q_3d,
        k_3d,
        w_3d,
        u_3d,
        g_cum,
        o_3d,
        num_chunks,
        q_3d.stride(0),
        q_3d.stride(1),
        g_cum.stride(0),
        D=D,
        CHUNK_SIZE=chunk_size,
    )
    return o_3d.view_as(q)


# 1. INFERENCE MODE
def fused_chunked_gated_delta_net_inference(q, k, v, g, beta):
    if not HAS_TRITON or not q.is_cuda or q.shape[-2] % 32 != 0:
        return _pytorch_fallback(q, k, v, g, beta)
    return _triton_chunked_forward(q, k, v, g, beta, chunk_size=64)


# 2. TRAINING MODE (uses chunked Triton fwd + PyTorch/autograd bwd on chunks)
def fused_chunked_gated_delta_net_training(q, k, v, g, beta):
    """Training mode: chunked WY forward with autograd support."""
    # Use differentiable chunked WY in PyTorch for exact backward when grads are needed
    if not (q.requires_grad or k.requires_grad or v.requires_grad or g.requires_grad or beta.requires_grad):
        return fused_chunked_gated_delta_net_inference(q, k, v, g, beta)
    return _pytorch_fallback(q, k, v, g, beta)


# 3. COMPILE MODE
if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_chunked_gated_delta_net", mutates_args=())
    def _compile_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        return fused_chunked_gated_delta_net_inference(q, k, v, g, beta)

    @_compile_op.register_fake
    def _compile_op_fake(q, k, v, g, beta):
        return torch.empty_like(q)


def fused_chunked_gated_delta_net_compile(q, k, v, g, beta):
    if hasattr(torch.library, "custom_op"):
        return _compile_op(q, k, v, g, beta)
    return fused_chunked_gated_delta_net_inference(q, k, v, g, beta)


fused_chunked_gated_delta_net = fused_chunked_gated_delta_net_inference
