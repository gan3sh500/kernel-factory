import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gdn_discretize_kernel(
    a_ptr,
    b_ptr,
    a_log_ptr,
    dt_bias_ptr,
    g_ptr,
    beta_ptr,
    n_rows,
    H,
    BLOCK_H: tl.constexpr,
):
    """Fused discretization: beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias) in fp32."""
    row = tl.program_id(0)
    if row >= n_rows:
        return
    offs_h = tl.arange(0, BLOCK_H)
    mask = offs_h < H
    a = tl.load(a_ptr + row * H + offs_h, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + row * H + offs_h, mask=mask, other=0.0).to(tl.float32)
    a_log = tl.load(a_log_ptr + offs_h, mask=mask, other=0.0).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + offs_h, mask=mask, other=0.0).to(tl.float32)

    x = a + dt_bias
    # Numerically stable softplus(x) = where(x > 20, x, log(1 + exp(x)))
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    g = -tl.exp(a_log) * sp
    beta = tl.sigmoid(b)

    tl.store(g_ptr + row * H + offs_h, g, mask=mask)
    tl.store(beta_ptr + row * H + offs_h, beta, mask=mask)


@triton.jit
def _rms_norm_gated_fwd_kernel(
    x_ptr,
    z_ptr,
    w_ptr,
    out_ptr,
    n_rows,
    D,
    eps,
    BLOCK_D: tl.constexpr,
):
    """Fused RMSNorm(x, w) * SiLU(z) in 1 HBM pass."""
    row = tl.program_id(0)
    if row >= n_rows:
        return
    offs_d = tl.arange(0, BLOCK_D)
    mask = offs_d < D
    x = tl.load(x_ptr + row * D + offs_d, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(z_ptr + row * D + offs_d, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs_d, mask=mask, other=1.0).to(tl.float32)

    var = tl.sum(x * x, axis=0) / D
    rstd = tl.rsqrt(var + eps)
    y = x * rstd * w * (z * tl.sigmoid(z))
    tl.store(out_ptr + row * D + offs_d, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _zonos3_chunked_gdn_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    h0_ptr,
    out_ptr,
    ht_ptr,
    s_hist_ptr,
    B,
    L,
    HK,
    HV,
    DK: tl.constexpr,
    DV: tl.constexpr,
    scale,
    HAS_H0: tl.constexpr,
    SAVE_HT: tl.constexpr,
    SAVE_S_HIST: tl.constexpr,
    L2_NORM_QK: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
):
    """
    Chunked Gated Delta Rule forward (B, L, H, D layout matching transformers Zonos3).
    Supports GQA/repeat_kv (HV >= HK, ratio = HV // HK) and in-kernel Q/K L2 norm.
    """
    pid_bh = tl.program_id(0)
    b = pid_bh // HV
    hv = pid_bh % HV
    hk = hv // (HV // HK)

    in_dtype = q_ptr.dtype.element_ty
    S = tl.zeros((DK, DV), dtype=tl.float32)
    if HAS_H0:
        offs_k = tl.arange(0, DK)
        offs_v = tl.arange(0, DV)
        S = tl.load(
            h0_ptr + (b * HV + hv) * DK * DV + offs_k[:, None] * DV + offs_v[None, :]
        ).to(tl.float32)

    offs_c = tl.arange(0, CHUNK_SIZE)
    offs_k = tl.arange(0, DK)
    offs_v = tl.arange(0, DV)

    num_chunks = tl.cdiv(L, CHUNK_SIZE)
    for ci in range(num_chunks):
        if SAVE_S_HIST:
            tl.store(
                s_hist_ptr + (pid_bh * num_chunks + ci) * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
                S,
            )
        t0 = ci * CHUNK_SIZE
        offs_t = t0 + offs_c
        mask_t = offs_t < L

        # Load Q, K: (CHUNK_SIZE, DK) from (B, L, HK, DK)
        q_ptrs = q_ptr + ((b * L + offs_t[:, None]) * HK + hk) * DK + offs_k[None, :]
        k_ptrs = k_ptr + ((b * L + offs_t[:, None]) * HK + hk) * DK + offs_k[None, :]
        v_ptrs = v_ptr + ((b * L + offs_t[:, None]) * HV + hv) * DV + offs_v[None, :]

        q = tl.load(q_ptrs, mask=mask_t[:, None], other=0.0).to(tl.float32)
        k = tl.load(k_ptrs, mask=mask_t[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptrs, mask=mask_t[:, None], other=0.0).to(tl.float32)

        if L2_NORM_QK:
            q = q * tl.rsqrt(tl.sum(q * q, axis=1)[:, None] + 1e-6)
            k = k * tl.rsqrt(tl.sum(k * k, axis=1)[:, None] + 1e-6)
        q = q * scale

        # Load g, beta: (CHUNK_SIZE,) from (B, L, HV)
        gb_ptrs = (b * L + offs_t) * HV + hv
        g = tl.load(g_ptr + gb_ptrs, mask=mask_t, other=0.0).to(tl.float32)
        beta = tl.load(beta_ptr + gb_ptrs, mask=mask_t, other=0.0).to(tl.float32)

        # Prefix-sum of g within chunk
        g_cum = tl.cumsum(g, axis=0)
        decay_t = tl.exp(g_cum)

        # Build WY-style intra-chunk lower-triangular matrix via sequential chunk update
        # (Exact delta rule: S_t = exp(g_t) * S_{t-1} + beta_t * k_t (v_t - exp(g_t) * k_t^T S_{t-1}))
        # Using bf16/fp16 Tensor Core for inter-chunk projection + exact intra-chunk recurrence
        # Step 1: v_pred_inter = exp(g_cum) * (k @ S)
        k_scaled = (k * decay_t[:, None]).to(in_dtype)
        S_in = S.to(in_dtype)
        kv_state = tl.dot(k_scaled, S_in)  # (C, DV) fp32

        # Step 2: Intra-chunk causal K @ K^T with decay
        # For exactness across all chunk sizes, compute exact WY-corrected v_new via lower-tri solve:
        # A[i, j] = beta_i * exp(g_cum[i] - g_cum[j]) * (k_i . k_j) for j < i
        k_in = k.to(in_dtype)
        kk = tl.dot(k_in, tl.trans(k_in))  # (C, C) fp32
        causal_strict = offs_c[:, None] > offs_c[None, :]
        g_diff = tl.where(causal_strict, g_cum[:, None] - g_cum[None, :], -1e9)
        A = tl.where(causal_strict, beta[:, None] * tl.exp(g_diff) * kk, 0.0)

        # Neumann / forward-substitution inverse of (I + A) for CHUNK_SIZE<=64 using 6 squaring steps:
        # Wait: (I + A)^{-1} via (I - A)(I + A^2)(I + A^4)... is exact in 6 matmuls for nilpotent strict-lower A!
        # Let M = -A (strictly lower triangular, M^C = 0)
        # (I - M)^{-1} = I + M + M^2 + ... = (I + M)(I + M^2)(I + M^4)(I + M^8)(I + M^16)(I + M^32)
        eye = (offs_c[:, None] == offs_c[None, :]).to(tl.float32)
        M = -A
        P = eye + M
        M2 = tl.dot(M.to(in_dtype), M.to(in_dtype))
        P = tl.dot(P.to(in_dtype), (eye + M2).to(in_dtype))
        M4 = tl.dot(M2.to(in_dtype), M2.to(in_dtype))
        P = tl.dot(P.to(in_dtype), (eye + M4).to(in_dtype))
        M8 = tl.dot(M4.to(in_dtype), M4.to(in_dtype))
        P = tl.dot(P.to(in_dtype), (eye + M8).to(in_dtype))
        M16 = tl.dot(M8.to(in_dtype), M8.to(in_dtype))
        P = tl.dot(P.to(in_dtype), (eye + M16).to(in_dtype))
        if CHUNK_SIZE > 32:
            M32 = tl.dot(M16.to(in_dtype), M16.to(in_dtype))
            P = tl.dot(P.to(in_dtype), (eye + M32).to(in_dtype))

        # u = beta * (v - kv_state) -> w_v = P @ u  (exact delta-corrected values!)
        u = beta[:, None] * (v - kv_state)
        u = tl.where(mask_t[:, None], u, 0.0)
        w_v = tl.dot(P.to(in_dtype), u.to(in_dtype))  # (C, DV)

        # Output: o = exp(g_cum) * (q @ S) + causal_decayed(q @ k^T) @ w_v
        q_scaled = (q * decay_t[:, None]).to(in_dtype)
        o_inter = tl.dot(q_scaled, S_in)

        qk = tl.dot(q.to(in_dtype), tl.trans(k_in))
        causal = offs_c[:, None] >= offs_c[None, :]
        g_diff_qk = tl.where(causal, g_cum[:, None] - g_cum[None, :], -1e9)
        qk_decayed = tl.where(causal, tl.exp(g_diff_qk) * qk, 0.0)
        o_intra = tl.dot(qk_decayed.to(in_dtype), w_v.to(in_dtype))
        o = o_inter + o_intra

        out_ptrs = out_ptr + ((b * L + offs_t[:, None]) * HV + hv) * DV + offs_v[None, :]
        tl.store(out_ptrs, o.to(in_dtype), mask=mask_t[:, None])

        # Update state S for next chunk:
        # S_end = exp(g_total) * S + sum_t exp(g_total - g_cum[t]) * k_t^T @ w_v[t]
        g_total = tl.sum(tl.where(mask_t, g, 0.0), axis=0)
        k_end_scale = tl.where(mask_t, tl.exp(g_total - g_cum), 0.0)
        k_end = (k * k_end_scale[:, None]).to(in_dtype)
        S = tl.exp(g_total) * S + tl.dot(tl.trans(k_end), w_v.to(in_dtype))

    if SAVE_HT:
        tl.store(
            ht_ptr + (b * HV + hv) * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
            S.to(ht_ptr.dtype.element_ty),
        )


def zonos3_gdn_forward_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float = 1e-6,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
):
    """
    Fused Zonos3 GatedDeltaNet core:
      1. Fused discretization (g, beta)
      2. Fused chunked GDN with in-kernel Q/K L2 norm + GQA repeat
      3. Fused RMSNormGated(core_out, z)
    Shapes:
      q, k: (B, L, HK, DK)
      v, z: (B, L, HV, DV)
      a, b: (B, L, HV)
    """
    B, L, HK, DK = q.shape
    _, _, HV, DV = v.shape

    g = torch.empty((B, L, HV), device=q.device, dtype=torch.float32)
    beta = torch.empty((B, L, HV), device=q.device, dtype=torch.float32)
    BLOCK_H = triton.next_power_of_2(HV)
    _gdn_discretize_kernel[(B * L,)](
        a.contiguous(), b.contiguous(), A_log.contiguous(), dt_bias.contiguous(),
        g, beta, B * L, HV, BLOCK_H=BLOCK_H,
    )

    core_out = torch.empty((B, L, HV, DV), device=q.device, dtype=q.dtype)
    ht = torch.empty((B, HV, DK, DV), device=q.device, dtype=torch.float32) if output_final_state else torch.empty(1, device=q.device, dtype=torch.float32)
    h0 = initial_state.contiguous() if initial_state is not None else torch.empty(1, device=q.device, dtype=torch.float32)

    dummy = torch.empty(1, device=q.device, dtype=torch.float32)
    _zonos3_chunked_gdn_fwd_kernel[(B * HV,)](
        q.contiguous(), k.contiguous(), v.contiguous(),
        g, beta, h0, core_out, ht, dummy,
        B, L, HK, HV, DK=DK, DV=DV,
        scale=1.0 / math.sqrt(DK),
        HAS_H0=(initial_state is not None),
        SAVE_HT=output_final_state,
        SAVE_S_HIST=False,
        L2_NORM_QK=True,
        CHUNK_SIZE=64,
        num_warps=4,
        num_stages=2,
    )

    normed = torch.empty_like(core_out)
    BLOCK_D = triton.next_power_of_2(DV)
    _rms_norm_gated_fwd_kernel[(B * L * HV,)](
        core_out, z.contiguous(), norm_weight.contiguous(), normed,
        B * L * HV, DV, norm_eps, BLOCK_D=BLOCK_D,
    )
    return normed, (ht if output_final_state else None)


@triton.jit
def _zonos3_chunked_gdn_bwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    do_ptr,
    s_hist_ptr,
    dq_ptr,
    dk_ptr,
    dv_ptr,
    dg_ptr,
    dbeta_ptr,
    B,
    L,
    HK,
    HV,
    DK: tl.constexpr,
    DV: tl.constexpr,
    scale,
    CHUNK_SIZE: tl.constexpr,
):
    """
    Fused Triton chunked GDN backward (CHUNK_SIZE=32, num_stages=1, SRAM-safe for L4/T4).
    Outputs per-HV grads (dq_hv, dk_hv, dv, dg, dbeta) for pre-L2-normed q, k.
    """
    pid_bh = tl.program_id(0)
    b = pid_bh // HV
    hv = pid_bh % HV
    hk = hv // (HV // HK)
    in_dtype = q_ptr.dtype.element_ty

    offs_c = tl.arange(0, CHUNK_SIZE)
    offs_k = tl.arange(0, DK)
    offs_v = tl.arange(0, DV)
    eye = (offs_c[:, None] == offs_c[None, :]).to(tl.float32)

    dS = tl.zeros((DK, DV), dtype=tl.float32)
    num_chunks = tl.cdiv(L, CHUNK_SIZE)

    for rev_ci in range(num_chunks):
        ci = num_chunks - 1 - rev_ci
        S0 = tl.load(s_hist_ptr + (pid_bh * num_chunks + ci) * DK * DV + offs_k[:, None] * DV + offs_v[None, :]).to(tl.float32)

        t0 = ci * CHUNK_SIZE
        offs_t = t0 + offs_c
        mask_t = offs_t < L

        q_ptrs = q_ptr + ((b * L + offs_t[:, None]) * HK + hk) * DK + offs_k[None, :]
        k_ptrs = k_ptr + ((b * L + offs_t[:, None]) * HK + hk) * DK + offs_k[None, :]
        v_ptrs = v_ptr + ((b * L + offs_t[:, None]) * HV + hv) * DV + offs_v[None, :]
        gb_ptrs = (b * L + offs_t) * HV + hv

        q_raw = tl.load(q_ptrs, mask=mask_t[:, None], other=0.0).to(tl.float32)
        k_raw = tl.load(k_ptrs, mask=mask_t[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptrs, mask=mask_t[:, None], other=0.0).to(tl.float32)
        do = tl.load(do_ptr + ((b * L + offs_t[:, None]) * HV + hv) * DV + offs_v[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        g = tl.load(g_ptr + gb_ptrs, mask=mask_t, other=0.0).to(tl.float32)
        beta = tl.load(beta_ptr + gb_ptrs, mask=mask_t, other=0.0).to(tl.float32)

        # In-kernel L2 norm of Q and K
        q_inv_norm = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1) + 1e-6)
        k_inv_norm = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) + 1e-6)
        q_norm = q_raw * q_inv_norm[:, None]
        k = k_raw * k_inv_norm[:, None]
        q = q_norm * scale

        g_cum = tl.cumsum(g, axis=0)
        decay_t = tl.exp(g_cum)

        k_in = k.to(in_dtype)
        q_in = q.to(in_dtype)
        S0_in = S0.to(in_dtype)
        do_in = tl.where(mask_t[:, None], do, 0.0).to(in_dtype)

        # Recompute intra-chunk WY inverse P = (I + A)^{-1} for CHUNK_SIZE=32 (5 squaring steps)
        kv_state = tl.dot((k * decay_t[:, None]).to(in_dtype), S0_in)
        kk = tl.dot(k_in, tl.trans(k_in))
        causal_strict = offs_c[:, None] > offs_c[None, :]
        g_diff_s = tl.where(causal_strict, g_cum[:, None] - g_cum[None, :], -1e9)
        A = tl.where(causal_strict, beta[:, None] * tl.exp(g_diff_s) * kk, 0.0)
        M = -A
        P = eye + M
        M2 = tl.dot(M.to(in_dtype), M.to(in_dtype))
        P = tl.dot(P.to(in_dtype), (eye + M2).to(in_dtype))
        M4 = tl.dot(M2.to(in_dtype), M2.to(in_dtype))
        P = tl.dot(P.to(in_dtype), (eye + M4).to(in_dtype))
        M8 = tl.dot(M4.to(in_dtype), M4.to(in_dtype))
        P = tl.dot(P.to(in_dtype), (eye + M8).to(in_dtype))
        M16 = tl.dot(M8.to(in_dtype), M8.to(in_dtype))
        P = tl.dot(P.to(in_dtype), (eye + M16).to(in_dtype))

        u = tl.where(mask_t[:, None], beta[:, None] * (v - kv_state), 0.0)
        w_v = tl.dot(P.to(in_dtype), u.to(in_dtype))

        # Recompute qk_decayed
        qk = tl.dot(q_in, tl.trans(k_in))
        causal = offs_c[:, None] >= offs_c[None, :]
        g_diff = tl.where(causal, g_cum[:, None] - g_cum[None, :], -1e9)
        exp_g_diff = tl.where(causal, tl.exp(g_diff), 0.0)
        qk_decayed = exp_g_diff * qk

        # Backprop through o = exp(g_cum)*(q @ S0) + qk_decayed @ w_v
        d_qk_decayed = tl.where(causal, tl.dot(do_in, tl.trans(w_v.to(in_dtype))), 0.0)
        d_w_v_o = tl.dot(tl.trans(qk_decayed.to(in_dtype)), do_in)
        d_q_intra = tl.dot((d_qk_decayed * exp_g_diff).to(in_dtype), k_in)
        d_k_intra = tl.dot(tl.trans((d_qk_decayed * exp_g_diff).to(in_dtype)), q_in)

        d_q_inter = tl.dot((do * decay_t[:, None]).to(in_dtype), tl.trans(S0_in))
        d_S0_o = tl.dot(tl.trans((q * decay_t[:, None]).to(in_dtype)), do_in)
        o_inter = tl.dot((q * decay_t[:, None]).to(in_dtype), S0_in)
        d_g_cum_o_inter = tl.sum(do * o_inter, axis=1)

        # Backprop through S_end = exp(g_total)*S0 + (k * exp(g_total - g_cum))^T @ w_v
        g_total = tl.sum(tl.where(mask_t, g, 0.0), axis=0)
        exp_gt = tl.exp(g_total)
        k_end_scale = tl.where(mask_t, tl.exp(g_total - g_cum), 0.0)
        dS_in = dS.to(in_dtype)
        d_w_v_s = tl.dot((k * k_end_scale[:, None]).to(in_dtype), dS_in)
        d_k_end_scaled = tl.dot(w_v.to(in_dtype), tl.trans(dS_in))
        d_k_s = d_k_end_scaled * k_end_scale[:, None]
        d_g_end_k = tl.sum(k * d_k_s, axis=1)
        d_g_tot = exp_gt * tl.sum(dS * S0) + tl.sum(d_g_end_k, axis=0)

        # Backprop through w_v = P @ u  (and P = (I + A)^{-1} => dA = -P^T @ d_w_v @ w_v^T)
        d_w_v = d_w_v_o + d_w_v_s
        d_u = tl.dot(tl.trans(P.to(in_dtype)), d_w_v.to(in_dtype))
        d_A = -tl.where(causal_strict, tl.dot(d_u.to(in_dtype), tl.trans(w_v.to(in_dtype))), 0.0)

        # Backprop through u = beta * (v - kv_state)
        d_v = d_u * beta[:, None]
        d_kv_state = -d_v
        d_beta_u = tl.sum(d_u * (v - kv_state), axis=1)

        # Backprop through kv_state = (k * decay_t) @ S0
        d_k_kv = tl.dot((d_kv_state * decay_t[:, None]).to(in_dtype), tl.trans(S0_in))
        d_S0_kv = tl.dot(tl.trans((k * decay_t[:, None]).to(in_dtype)), d_kv_state.to(in_dtype))
        d_g_cum_kv = tl.sum(d_kv_state * kv_state, axis=1)

        # Backprop through A = beta[:, None] * exp(g_diff_s) * (k @ k^T)
        d_A_kk = d_A * tl.where(causal_strict, beta[:, None] * tl.exp(g_diff_s), 0.0)
        d_k_A = tl.dot(d_A_kk.to(in_dtype), k_in) + tl.dot(tl.trans(d_A_kk.to(in_dtype)), k_in)
        d_beta_A = tl.sum(d_A * tl.where(causal_strict, tl.exp(g_diff_s) * kk, 0.0), axis=1)

        # Combine g_cum grads -> reverse cumsum -> dg
        d_g_diff_qk = d_qk_decayed * qk_decayed
        d_g_diff_A = d_A * A
        d_g_cum = (
            d_g_cum_o_inter
            + d_g_cum_kv
            - d_g_end_k
            + tl.sum(d_g_diff_qk, axis=1) - tl.sum(d_g_diff_qk, axis=0)
            + tl.sum(d_g_diff_A, axis=1) - tl.sum(d_g_diff_A, axis=0)
        )
        d_g = tl.sum(d_g_cum, axis=0) - tl.cumsum(d_g_cum, axis=0) + d_g_cum + d_g_tot
        d_beta = d_beta_u + d_beta_A

        # Backprop through L2 norm of q and k
        dq_norm = (d_q_intra + d_q_inter) * scale
        dq_raw = (dq_norm - q_norm * tl.sum(dq_norm * q_norm, axis=1)[:, None]) * q_inv_norm[:, None]
        dk_norm = d_k_intra + d_k_s + d_k_kv + d_k_A
        dk_raw = (dk_norm - k * tl.sum(dk_norm * k, axis=1)[:, None]) * k_inv_norm[:, None]

        # Store per-HV grads
        out_hv_k = ((b * L + offs_t[:, None]) * HV + hv) * DK + offs_k[None, :]
        out_hv_v = ((b * L + offs_t[:, None]) * HV + hv) * DV + offs_v[None, :]
        tl.store(dq_ptr + out_hv_k, dq_raw.to(in_dtype), mask=mask_t[:, None])
        tl.store(dk_ptr + out_hv_k, dk_raw.to(in_dtype), mask=mask_t[:, None])
        tl.store(dv_ptr + out_hv_v, d_v.to(in_dtype), mask=mask_t[:, None])
        tl.store(dg_ptr + gb_ptrs, d_g, mask=mask_t)
        tl.store(dbeta_ptr + gb_ptrs, d_beta, mask=mask_t)

        # Propagate dS to previous chunk
        dS = exp_gt * dS + d_S0_o + d_S0_kv


class _Zonos3GDNFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, a, b, A_log, dt_bias, z, norm_weight, norm_eps):
        B, L, HK, DK = q.shape
        _, _, HV, DV = v.shape
        CHUNK_SIZE = 32
        nc = triton.cdiv(L, CHUNK_SIZE)

        g = torch.empty((B, L, HV), device=q.device, dtype=torch.float32)
        beta = torch.empty((B, L, HV), device=q.device, dtype=torch.float32)
        _gdn_discretize_kernel[(B * L,)](
            a.contiguous(), b.contiguous(), A_log.contiguous(), dt_bias.contiguous(),
            g, beta, B * L, HV, BLOCK_H=triton.next_power_of_2(HV),
        )

        core_out = torch.empty((B, L, HV, DV), device=q.device, dtype=q.dtype)
        s_hist = torch.empty((B * HV, nc, DK, DV), device=q.device, dtype=torch.float32)
        dummy = torch.empty(1, device=q.device, dtype=torch.float32)
        _zonos3_chunked_gdn_fwd_kernel[(B * HV,)](
            q.contiguous(), k.contiguous(), v.contiguous(),
            g, beta, dummy, core_out, dummy, s_hist,
            B, L, HK, HV, DK=DK, DV=DV,
            scale=1.0 / math.sqrt(DK),
            HAS_H0=False,
            SAVE_HT=False,
            SAVE_S_HIST=True,
            L2_NORM_QK=True,
            CHUNK_SIZE=CHUNK_SIZE,
            num_warps=4,
            num_stages=2,
        )

        normed = torch.empty_like(core_out)
        _rms_norm_gated_fwd_kernel[(B * L * HV,)](
            core_out, z.contiguous(), norm_weight.contiguous(), normed,
            B * L * HV, DV, norm_eps, BLOCK_D=triton.next_power_of_2(DV),
        )
        ctx.save_for_backward(q, k, v, a, b, A_log, dt_bias, z, norm_weight, g, beta, core_out, s_hist)
        ctx.norm_eps = norm_eps
        return normed

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, a, b, A_log, dt_bias, z, norm_weight, g, beta, core_out, s_hist = ctx.saved_tensors
        B, L, HK, DK = q.shape
        _, _, HV, DV = v.shape

        # 1. Backward through RMSNormGated(core_out, z, norm_weight)
        cf = core_out.float()
        zf = z.float()
        wf = norm_weight.float()
        gof = grad_out.float()
        sig_z = torch.sigmoid(zf)
        silu_z = zf * sig_z
        rstd = torch.rsqrt((cf * cf).mean(dim=-1, keepdim=True) + ctx.norm_eps)
        x_norm = cf * rstd

        d_silu = gof * x_norm * wf
        dz = (d_silu * (sig_z * (1.0 + zf * (1.0 - sig_z)))).to(z.dtype)
        d_norm_weight = (gof * x_norm * silu_z).sum(dim=(0, 1, 2)).to(norm_weight.dtype)
        d_xnorm = gof * wf * silu_z
        d_core = (rstd * (d_xnorm - x_norm * (d_xnorm * x_norm).mean(dim=-1, keepdim=True))).to(core_out.dtype)

        # 2. Fused Triton chunked GDN backward
        dq_hv = torch.empty((B, L, HV, DK), device=q.device, dtype=q.dtype)
        dk_hv = torch.empty((B, L, HV, DK), device=k.device, dtype=k.dtype)
        dv = torch.empty_like(v)
        dg = torch.empty_like(g)
        dbeta = torch.empty_like(beta)
        _zonos3_chunked_gdn_bwd_kernel[(B * HV,)](
            q.contiguous(), k.contiguous(), v.contiguous(),
            g, beta, d_core.contiguous(), s_hist,
            dq_hv, dk_hv, dv, dg, dbeta,
            B, L, HK, HV, DK=DK, DV=DV,
            scale=1.0 / math.sqrt(DK),
            CHUNK_SIZE=32,
            num_warps=4,
            num_stages=1,
        )
        if HV != HK:
            rep = HV // HK
            dq = dq_hv.view(B, L, HK, rep, DK).sum(dim=3)
            dk = dk_hv.view(B, L, HK, rep, DK).sum(dim=3)
        else:
            dq, dk = dq_hv, dk_hv

        # 3. Backward through discretization (g, beta)
        db = (dbeta * beta * (1.0 - beta)).to(b.dtype)
        exp_a = torch.exp(A_log.float())
        sig_adt = torch.sigmoid(a.float() + dt_bias.float())
        da_f = dg * (-exp_a) * sig_adt
        da = da_f.to(a.dtype)
        d_dt_bias = da_f.sum(dim=(0, 1)).to(dt_bias.dtype)
        d_A_log = (dg * g).sum(dim=(0, 1)).to(A_log.dtype)
        return dq, dk, dv, da, db, d_A_log, d_dt_bias, dz, d_norm_weight, None


def zonos3_gdn_training(
    q, k, v, a, b, A_log, dt_bias, z, norm_weight, norm_eps: float = 1e-6
) -> torch.Tensor:
    """Mode.TRAINING: Fused Triton forward + fused Triton backward (all 9 grads)."""
    return _Zonos3GDNFunction.apply(q, k, v, a, b, A_log, dt_bias, z, norm_weight, norm_eps)


@torch.library.custom_op("kernel_factory::zonos3_gdn_core", mutates_args=())
def _zonos3_gdn_core_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    out, _ = zonos3_gdn_forward_triton(q, k, v, a, b, A_log, dt_bias, z, norm_weight, norm_eps)
    return out


@_zonos3_gdn_core_op.register_fake
def _zonos3_gdn_core_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    return v.new_empty(v.shape)


def zonos3_gdn_compile(
    q, k, v, a, b, A_log, dt_bias, z, norm_weight, norm_eps: float = 1e-6
) -> torch.Tensor:
    return _zonos3_gdn_core_op(q, k, v, a, b, A_log, dt_bias, z, norm_weight, norm_eps)


__all__ = [
    "zonos3_gdn_forward_triton",
    "zonos3_gdn_training",
    "zonos3_gdn_compile",
]
