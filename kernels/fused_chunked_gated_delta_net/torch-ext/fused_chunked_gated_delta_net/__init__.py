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
        key=["D", "CHUNK_SIZE", "SAVE_CHUNK_STATES"],
    )
    @triton.jit
    def _chunked_state_scan_kernel(
        q_ptr,
        k_ptr,
        w_ptr,
        u_ptr,
        g_cum_ptr,
        o_ptr,
        s_chunk_ptr,
        num_chunks,
        stride_bh_l,
        stride_l,
        stride_g_bh,
        stride_sc_bh,
        stride_sc_c,
        D: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        SAVE_CHUNK_STATES: tl.constexpr,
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
        if SAVE_CHUNK_STATES:
            sc_base = s_chunk_ptr + bh * stride_sc_bh
            s_offs = offs_d[:, None] * D + offs_d[None, :]

        for c in range(num_chunks):
            if SAVE_CHUNK_STATES:
                tl.store(sc_base + c * stride_sc_c + s_offs, S)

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

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4, num_stages=1),
            triton.Config({}, num_warps=4, num_stages=2),
        ],
        key=["D", "CHUNK_SIZE"],
    )
    @triton.jit
    def _chunked_bwd_dS_scan_kernel(
        q_ptr,
        k_ptr,
        w_ptr,
        g_cum_ptr,
        do_ptr,
        ds_chunk_ptr,
        num_chunks,
        stride_bh_l,
        stride_l,
        stride_g_bh,
        stride_sc_bh,
        stride_sc_c,
        D: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
    ):
        """Reverse inter-chunk Tensor-Core scan computing dS_next for every chunk."""
        bh = tl.program_id(0)
        offs_c = tl.arange(0, CHUNK_SIZE)
        offs_d = tl.arange(0, D)
        s_offs = offs_d[:, None] * D + offs_d[None, :]

        dS = tl.zeros((D, D), dtype=tl.float32)

        q_base = q_ptr + bh * stride_bh_l
        k_base = k_ptr + bh * stride_bh_l
        w_base = w_ptr + bh * stride_bh_l
        do_base = do_ptr + bh * stride_bh_l
        gc_base = g_cum_ptr + bh * stride_g_bh
        dsc_base = ds_chunk_ptr + bh * stride_sc_bh

        for step in range(num_chunks):
            c = num_chunks - 1 - step
            # Store dS entering chunk c from chunk c+1
            tl.store(dsc_base + c * stride_sc_c + s_offs, dS)

            t_start = c * CHUNK_SIZE
            G_c = tl.load(gc_base + t_start + offs_c)
            G_last = tl.load(gc_base + t_start + CHUNK_SIZE - 1)

            q_raw = tl.load(q_base + (t_start + offs_c)[:, None] * stride_l + offs_d[None, :], eviction_policy="evict_first")
            k_raw = tl.load(k_base + (t_start + offs_c)[:, None] * stride_l + offs_d[None, :], eviction_policy="evict_first")
            W_raw = tl.load(w_base + (t_start + offs_c)[:, None] * stride_l + offs_d[None, :], eviction_policy="evict_first")
            do_raw = tl.load(do_base + (t_start + offs_c)[:, None] * stride_l + offs_d[None, :], eviction_policy="evict_first")
            in_dtype = q_raw.dtype

            qk = tl.dot(q_raw, tl.trans(k_raw)).to(tl.float32)
            intra_decay = tl.exp(tl.where(offs_c[:, None] >= offs_c[None, :], G_c[:, None] - G_c[None, :], -1.0e9))
            attn = tl.where(offs_c[:, None] >= offs_c[None, :], qk * intra_decay, 0.0).to(in_dtype)

            k_scaled = (k_raw.to(tl.float32) * tl.exp(G_last - G_c)[:, None]).to(in_dtype)
            dU_adj = (tl.dot(tl.trans(attn), do_raw).to(tl.float32) + tl.dot(k_scaled, dS.to(in_dtype)).to(tl.float32)).to(in_dtype)

            q_scaled = (q_raw.to(tl.float32) * tl.exp(G_c)[:, None]).to(in_dtype)
            dS = tl.exp(G_last) * dS + tl.dot(tl.trans(q_scaled), do_raw).to(tl.float32) - tl.dot(tl.trans(W_raw), dU_adj).to(tl.float32)

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4, num_stages=1),
            triton.Config({}, num_warps=8, num_stages=1),
        ],
        key=["D", "CHUNK_SIZE"],
    )
    @triton.jit
    def _chunked_bwd_parallel_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        do_ptr,
        s_chunk_ptr,
        ds_chunk_ptr,
        dq_ptr,
        dk_ptr,
        dv_ptr,
        dg_ptr,
        dbeta_ptr,
        stride_bh_l,
        stride_l,
        stride_g_bh,
        stride_sc_bh,
        stride_sc_c,
        D: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
    ):
        """Parallel per-chunk exact backward using (S_chunk[c], dS_chunk[c])."""
        c = tl.program_id(0)
        bh = tl.program_id(1)
        offs = tl.arange(0, D)
        s_offs = offs[:, None] * D + offs[None, :]
        t_start = c * CHUNK_SIZE

        q_base = q_ptr + bh * stride_bh_l
        k_base = k_ptr + bh * stride_bh_l
        v_base = v_ptr + bh * stride_bh_l
        do_base = do_ptr + bh * stride_bh_l
        dq_base = dq_ptr + bh * stride_bh_l
        dk_base = dk_ptr + bh * stride_bh_l
        dv_base = dv_ptr + bh * stride_bh_l
        g_base = g_ptr + bh * stride_g_bh
        b_base = beta_ptr + bh * stride_g_bh
        dg_base = dg_ptr + bh * stride_g_bh
        db_base = dbeta_ptr + bh * stride_g_bh

        # Recompute forward states within this chunk (only CHUNK_SIZE steps) to get S_end,
        # or run reverse using stored S_chunk[c] + dS_chunk[c]
        S = tl.load(s_chunk_ptr + bh * stride_sc_bh + c * stride_sc_c + s_offs)
        dS = tl.load(ds_chunk_ptr + bh * stride_sc_bh + c * stride_sc_c + s_offs)

        # Forward pass over chunk to reach S_end (kept in SRAM)
        for i in range(CHUNK_SIZE):
            t = t_start + i
            alpha = tl.exp(tl.load(g_base + t).to(tl.float32))
            beta = tl.load(b_base + t).to(tl.float32)
            k_t = tl.load(k_base + t * stride_l + offs).to(tl.float32)
            v_t = tl.load(v_base + t * stride_l + offs).to(tl.float32)
            S = alpha * S
            v_hat = tl.sum(S * k_t[:, None], axis=0)
            S = S + k_t[:, None] * (beta * (v_t - v_hat))[None, :]

        # Reverse pass over chunk (inverting rank-1 update: S_prev = (S - k*delta^T) / alpha)
        for step in range(CHUNK_SIZE):
            t = t_start + CHUNK_SIZE - 1 - step
            alpha = tl.exp(tl.load(g_base + t).to(tl.float32))
            beta = tl.load(b_base + t).to(tl.float32)
            k_t = tl.load(k_base + t * stride_l + offs).to(tl.float32)
            v_t = tl.load(v_base + t * stride_l + offs).to(tl.float32)
            q_t = tl.load(q_base + t * stride_l + offs).to(tl.float32)
            do_t = tl.load(do_base + t * stride_l + offs).to(tl.float32)

            dq_t = tl.sum(S * do_t[None, :], axis=1)
            dS = dS + q_t[:, None] * do_t[None, :]

            # Recover S_decayed from S: S = S_decayed + k * beta * (v - S_decayed^T k)
            # => S^T k = (1 - beta * ||k||^2) * (S_decayed^T k) + beta * ||k||^2 * v
            k_norm2 = tl.sum(k_t * k_t, axis=0)
            sk = tl.sum(S * k_t[:, None], axis=0)
            v_hat = (sk - beta * k_norm2 * v_t) / (1.0 - beta * k_norm2 + 1.0e-12)
            err = v_t - v_hat
            delta = beta * err
            S_decayed = S - k_t[:, None] * delta[None, :]
            S_prev = S_decayed / (alpha + 1.0e-12)

            ddelta = tl.sum(dS * k_t[:, None], axis=0)
            dk_t = tl.sum(dS * delta[None, :], axis=1)
            dbeta_t = tl.sum(ddelta * err, axis=0)
            dv_t = beta * ddelta
            dv_hat = -beta * ddelta

            dk_t = dk_t + tl.sum(S_decayed * dv_hat[None, :], axis=1)
            dS_decayed = dS + k_t[:, None] * dv_hat[None, :]
            dg_t = alpha * tl.sum(dS_decayed * S_prev)
            dS = alpha * dS_decayed
            S = S_prev

            tl.store(dq_base + t * stride_l + offs, dq_t)
            tl.store(dk_base + t * stride_l + offs, dk_t)
            tl.store(dv_base + t * stride_l + offs, dv_t)
            tl.store(dg_base + t, dg_t)
            tl.store(db_base + t, dbeta_t)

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


def _triton_chunked_forward(q, k, v, g, beta, chunk_size: int = 64, save_chunk_states: bool = False):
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
    s_chunk = (
        torch.empty((BH, num_chunks, D, D), device=q.device, dtype=torch.float32)
        if save_chunk_states
        else q_3d
    )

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
        s_chunk,
        num_chunks,
        q_3d.stride(0),
        q_3d.stride(1),
        g_cum.stride(0),
        s_chunk.stride(0) if save_chunk_states else 0,
        s_chunk.stride(1) if save_chunk_states else 0,
        D=D,
        CHUNK_SIZE=chunk_size,
        SAVE_CHUNK_STATES=save_chunk_states,
    )
    if save_chunk_states:
        return o_3d.view_as(q), w_3d, g_cum, s_chunk, chunk_size
    return o_3d.view_as(q)


# 1. INFERENCE MODE
def fused_chunked_gated_delta_net_inference(q, k, v, g, beta):
    if not HAS_TRITON or not q.is_cuda or q.shape[-2] % 32 != 0:
        return _pytorch_fallback(q, k, v, g, beta)
    return _triton_chunked_forward(q, k, v, g, beta, chunk_size=64, save_chunk_states=False)


# 2. TRAINING MODE (Chunked WY forward + 2-stage parallel Triton backward)
class _FusedChunkedGatedDeltaNetFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta):
        o, w_3d, g_cum, s_chunk, chunk_size = _triton_chunked_forward(
            q, k, v, g, beta, chunk_size=64, save_chunk_states=True
        )
        ctx.save_for_backward(q, k, v, g, beta, w_3d, g_cum, s_chunk)
        ctx.chunk_size = chunk_size
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, g, beta, w_3d, g_cum, s_chunk = ctx.saved_tensors
        B, H, L, D = q.shape
        BH = B * H
        cs = ctx.chunk_size
        num_chunks = L // cs

        q_3d = q.contiguous().view(BH, L, D)
        k_3d = k.contiguous().view(BH, L, D)
        v_3d = v.contiguous().view(BH, L, D)
        do_3d = do.contiguous().view(BH, L, D)
        g_2d = g.contiguous().view(BH, L)
        b_2d = beta.contiguous().view(BH, L)

        ds_chunk = torch.empty((BH, num_chunks, D, D), device=q.device, dtype=torch.float32)
        _chunked_bwd_dS_scan_kernel[(BH,)](
            q_3d,
            k_3d,
            w_3d,
            g_cum,
            do_3d,
            ds_chunk,
            num_chunks,
            q_3d.stride(0),
            q_3d.stride(1),
            g_cum.stride(0),
            ds_chunk.stride(0),
            ds_chunk.stride(1),
            D=D,
            CHUNK_SIZE=cs,
        )

        dq_3d = torch.empty_like(q_3d)
        dk_3d = torch.empty_like(k_3d)
        dv_3d = torch.empty_like(v_3d)
        dg_2d = torch.empty_like(g_2d)
        db_2d = torch.empty_like(b_2d)

        _chunked_bwd_parallel_kernel[(num_chunks, BH)](
            q_3d,
            k_3d,
            v_3d,
            g_2d,
            b_2d,
            do_3d,
            s_chunk,
            ds_chunk,
            dq_3d,
            dk_3d,
            dv_3d,
            dg_2d,
            db_2d,
            q_3d.stride(0),
            q_3d.stride(1),
            g_2d.stride(0),
            s_chunk.stride(0),
            s_chunk.stride(1),
            D=D,
            CHUNK_SIZE=cs,
        )
        return (
            dq_3d.view_as(q),
            dk_3d.view_as(k),
            dv_3d.view_as(v),
            dg_2d.view_as(g),
            db_2d.view_as(beta),
        )


def fused_chunked_gated_delta_net_training(q, k, v, g, beta):
    """Training mode: chunked WY forward + parallel chunked Triton backward."""
    if not HAS_TRITON or not q.is_cuda or q.shape[-2] % 32 != 0:
        return _pytorch_fallback(q, k, v, g, beta)
    return _FusedChunkedGatedDeltaNetFn.apply(q, k, v, g, beta)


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
