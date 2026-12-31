import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mlstm_chunked_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    i_ptr,
    f_ptr,
    c0_ptr,
    n0_ptr,
    m0_ptr,
    out_ptr,
    ct_ptr,
    nt_ptr,
    mt_ptr,
    c_hist_ptr,
    n_hist_ptr,
    m_hist_ptr,
    B,
    H,
    L,
    DK: tl.constexpr,
    DV: tl.constexpr,
    scale,
    eps,
    HAS_STATE: tl.constexpr,
    SAVE_STATE: tl.constexpr,
    SAVE_CHUNK_STATES: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
):
    """
    Exact chunked mLSTM forward kernel (B, H, L, D layout matching transformers xLSTM).
    Uses bf16/fp16 Tensor Core tl.dot with exact log-space m-stabilizer and SRAM-resident (C, n, m).
    """
    pid_bh = tl.program_id(0)
    in_dtype = q_ptr.dtype.element_ty

    offs_c = tl.arange(0, CHUNK_SIZE)
    offs_k = tl.arange(0, DK)
    offs_v = tl.arange(0, DV)

    C = tl.zeros((DK, DV), dtype=tl.float32)
    n_vec = tl.zeros((DK,), dtype=tl.float32)
    m_sca = 0.0

    if HAS_STATE:
        C = tl.load(c0_ptr + pid_bh * DK * DV + offs_k[:, None] * DV + offs_v[None, :]).to(tl.float32)
        n_vec = tl.load(n0_ptr + pid_bh * DK + offs_k).to(tl.float32)
        m_sca = tl.load(m0_ptr + pid_bh).to(tl.float32)

    base_qk = pid_bh * L * DK
    base_v = pid_bh * L * DV
    base_if = pid_bh * L

    num_chunks = tl.cdiv(L, CHUNK_SIZE)
    for ci in range(num_chunks):
        if SAVE_CHUNK_STATES:
            hist_idx = pid_bh * num_chunks + ci
            tl.store(c_hist_ptr + hist_idx * DK * DV + offs_k[:, None] * DV + offs_v[None, :], C)
            tl.store(n_hist_ptr + hist_idx * DK + offs_k, n_vec)
            tl.store(m_hist_ptr + hist_idx, m_sca)

        t0 = ci * CHUNK_SIZE
        offs_t = t0 + offs_c
        mask_t = offs_t < L

        q = tl.load(q_ptr + base_qk + offs_t[:, None] * DK + offs_k[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        k = tl.load(k_ptr + base_qk + offs_t[:, None] * DK + offs_k[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptr + base_v + offs_t[:, None] * DV + offs_v[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        ig = tl.load(i_ptr + base_if + offs_t, mask=mask_t, other=-1e9).to(tl.float32)
        fg = tl.load(f_ptr + base_if + offs_t, mask=mask_t, other=0.0).to(tl.float32)

        neg_fg = -fg
        f_log = -tl.where(neg_fg > 20.0, neg_fg, tl.log(1.0 + tl.exp(neg_fg)))
        f_log = tl.where(mask_t, f_log, 0.0)
        f_cum = tl.cumsum(f_log, axis=0)

        m_inter = f_cum + m_sca
        causal = offs_c[:, None] >= offs_c[None, :]
        log_w = tl.where(causal & mask_t[None, :], f_cum[:, None] - f_cum[None, :] + ig[None, :], -1e9)
        m_intra = tl.max(log_w, axis=1)
        m_t = tl.maximum(m_inter, m_intra)

        q_scaled = (q * scale).to(tl.float32)
        q_in = q_scaled.to(in_dtype)
        inter_scale = tl.exp(m_inter - m_t)
        h_inter = tl.dot(q_in, C.to(in_dtype)) * inter_scale[:, None]
        n_inter = tl.sum(q_scaled * n_vec[None, :], axis=1) * inter_scale

        D_mat = tl.where(causal & mask_t[None, :], tl.exp(log_w - m_t[:, None]), 0.0)
        qk = tl.dot(q_in, tl.trans(k.to(in_dtype)))
        S_mat = qk * D_mat
        h_intra = tl.dot(S_mat.to(in_dtype), v.to(in_dtype))
        n_intra = tl.sum(S_mat, axis=1)

        h_num = h_inter + h_intra
        qn = n_inter + n_intra
        h_denom = tl.maximum(tl.abs(qn), tl.exp(-m_t)) + eps
        h_out = h_num / h_denom[:, None]

        tl.store(out_ptr + base_v + offs_t[:, None] * DV + offs_v[None, :], h_out.to(in_dtype), mask=mask_t[:, None])

        f_total = tl.sum(f_log, axis=0)
        log_w_end = tl.where(mask_t, f_total - f_cum + ig, -1e9)
        m_end_inter = f_total + m_sca
        m_end_intra = tl.max(log_w_end, axis=0)
        m_new = tl.maximum(m_end_inter, m_end_intra)

        c_decay = tl.exp(m_end_inter - m_new)
        k_weight = tl.where(mask_t, tl.exp(log_w_end - m_new), 0.0)
        k_scaled = (k * k_weight[:, None]).to(in_dtype)

        C = c_decay * C + tl.dot(tl.trans(k_scaled), v.to(in_dtype))
        n_vec = c_decay * n_vec + tl.sum(k * k_weight[:, None], axis=0)
        m_sca = m_new

    if SAVE_STATE:
        tl.store(ct_ptr + pid_bh * DK * DV + offs_k[:, None] * DV + offs_v[None, :], C)
        tl.store(nt_ptr + pid_bh * DK + offs_k, n_vec)
        tl.store(mt_ptr + pid_bh, m_sca)


@triton.jit
def _mlstm_bwd_dstate_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    i_ptr,
    f_ptr,
    dout_ptr,
    c_hist_ptr,
    n_hist_ptr,
    m_hist_ptr,
    dc_hist_ptr,
    dn_hist_ptr,
    B,
    H,
    L,
    DK: tl.constexpr,
    DV: tl.constexpr,
    scale,
    eps,
    CHUNK_SIZE: tl.constexpr,
):
    """
    Stage 1 of parallel mLSTM backward: lean reverse scan over chunks to produce
    per-chunk incoming gradients (dC_hist[ci], dn_hist[ci]).
    """
    pid_bh = tl.program_id(0)
    in_dtype = q_ptr.dtype.element_ty

    offs_c = tl.arange(0, CHUNK_SIZE)
    offs_k = tl.arange(0, DK)
    offs_v = tl.arange(0, DV)

    base_qk = pid_bh * L * DK
    base_v = pid_bh * L * DV
    base_if = pid_bh * L

    dC = tl.zeros((DK, DV), dtype=tl.float32)
    dn = tl.zeros((DK,), dtype=tl.float32)

    num_chunks = tl.cdiv(L, CHUNK_SIZE)
    for rev_ci in range(num_chunks):
        ci = num_chunks - 1 - rev_ci
        hist_idx = pid_bh * num_chunks + ci

        # Store incoming (dC, dn) for chunk ci before updating for ci-1
        tl.store(dc_hist_ptr + hist_idx * DK * DV + offs_k[:, None] * DV + offs_v[None, :], dC)
        tl.store(dn_hist_ptr + hist_idx * DK + offs_k, dn)

        if ci > 0:
            C0 = tl.load(c_hist_ptr + hist_idx * DK * DV + offs_k[:, None] * DV + offs_v[None, :]).to(tl.float32)
            n0 = tl.load(n_hist_ptr + hist_idx * DK + offs_k).to(tl.float32)
            m0 = tl.load(m_hist_ptr + hist_idx).to(tl.float32)

            t0 = ci * CHUNK_SIZE
            offs_t = t0 + offs_c
            mask_t = offs_t < L

            q = tl.load(q_ptr + base_qk + offs_t[:, None] * DK + offs_k[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
            k = tl.load(k_ptr + base_qk + offs_t[:, None] * DK + offs_k[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
            v = tl.load(v_ptr + base_v + offs_t[:, None] * DV + offs_v[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
            ig = tl.load(i_ptr + base_if + offs_t, mask=mask_t, other=-1e9).to(tl.float32)
            fg = tl.load(f_ptr + base_if + offs_t, mask=mask_t, other=0.0).to(tl.float32)
            dh = tl.load(dout_ptr + base_v + offs_t[:, None] * DV + offs_v[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)

            neg_fg = -fg
            f_log = -tl.where(neg_fg > 20.0, neg_fg, tl.log(1.0 + tl.exp(neg_fg)))
            f_log = tl.where(mask_t, f_log, 0.0)
            f_cum = tl.cumsum(f_log, axis=0)

            m_inter = f_cum + m0
            causal = offs_c[:, None] >= offs_c[None, :]
            log_w = tl.where(causal & mask_t[None, :], f_cum[:, None] - f_cum[None, :] + ig[None, :], -1e9)
            m_t = tl.maximum(m_inter, tl.max(log_w, axis=1))

            q_scaled = (q * scale).to(tl.float32)
            q_in = q_scaled.to(in_dtype)
            inter_scale = tl.exp(m_inter - m_t)
            h_inter = tl.dot(q_in, C0.to(in_dtype)) * inter_scale[:, None]
            n_inter = tl.sum(q_scaled * n0[None, :], axis=1) * inter_scale

            D_mat = tl.where(causal & mask_t[None, :], tl.exp(log_w - m_t[:, None]), 0.0)
            S_mat = tl.dot(q_in, tl.trans(k.to(in_dtype))) * D_mat
            h_intra = tl.dot(S_mat.to(in_dtype), v.to(in_dtype))
            n_intra = tl.sum(S_mat, axis=1)

            h_num = h_inter + h_intra
            qn = n_inter + n_intra
            exp_neg_mt = tl.exp(-m_t)
            use_qn = tl.abs(qn) >= exp_neg_mt
            h_denom = tl.maximum(tl.abs(qn), exp_neg_mt) + eps
            h_out = h_num / h_denom[:, None]

            d_h_num = tl.where(mask_t[:, None], dh / h_denom[:, None], 0.0)
            d_denom = tl.where(mask_t, -tl.sum(dh * h_out, axis=1) / h_denom, 0.0)
            d_qn = tl.where(use_qn, d_denom * tl.where(qn >= 0.0, 1.0, -1.0), 0.0)

            d_C_from_h = tl.dot(tl.trans((q_scaled * inter_scale[:, None]).to(in_dtype)), d_h_num.to(in_dtype))
            d_n_from_h = tl.sum(q_scaled * (d_qn * inter_scale)[:, None], axis=0)

            f_total = tl.sum(f_log, axis=0)
            log_w_end = tl.where(mask_t, f_total - f_cum + ig, -1e9)
            m_end_inter = f_total + m0
            m_new = tl.maximum(m_end_inter, tl.max(log_w_end, axis=0))
            c_decay = tl.exp(m_end_inter - m_new)

            dC = (c_decay * dC + d_C_from_h).to(tl.float32)
            dn = (c_decay * dn + d_n_from_h).to(tl.float32)


@triton.jit
def _mlstm_bwd_dqkv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    i_ptr,
    f_ptr,
    dout_ptr,
    c_hist_ptr,
    n_hist_ptr,
    m_hist_ptr,
    dc_hist_ptr,
    dn_hist_ptr,
    dq_ptr,
    dk_ptr,
    dv_ptr,
    di_ptr,
    df_ptr,
    B,
    H,
    L,
    DK: tl.constexpr,
    DV: tl.constexpr,
    scale,
    eps,
    CHUNK_SIZE: tl.constexpr,
):
    """
    Stage 2 of parallel mLSTM backward: 100% parallel across (B * H, num_chunks)!
    Computes all 5 gradients (dq, dk, dv, di, df) for chunk `ci` in parallel across all SMs.
    """
    pid_bh = tl.program_id(0)
    ci = tl.program_id(1)
    in_dtype = q_ptr.dtype.element_ty

    offs_c = tl.arange(0, CHUNK_SIZE)
    offs_k = tl.arange(0, DK)
    offs_v = tl.arange(0, DV)

    base_qk = pid_bh * L * DK
    base_v = pid_bh * L * DV
    base_if = pid_bh * L
    num_chunks = tl.cdiv(L, CHUNK_SIZE)
    hist_idx = pid_bh * num_chunks + ci

    C0 = tl.load(c_hist_ptr + hist_idx * DK * DV + offs_k[:, None] * DV + offs_v[None, :]).to(tl.float32)
    n0 = tl.load(n_hist_ptr + hist_idx * DK + offs_k).to(tl.float32)
    m0 = tl.load(m_hist_ptr + hist_idx).to(tl.float32)
    dC = tl.load(dc_hist_ptr + hist_idx * DK * DV + offs_k[:, None] * DV + offs_v[None, :]).to(tl.float32)
    dn = tl.load(dn_hist_ptr + hist_idx * DK + offs_k).to(tl.float32)

    t0 = ci * CHUNK_SIZE
    offs_t = t0 + offs_c
    mask_t = offs_t < L

    q = tl.load(q_ptr + base_qk + offs_t[:, None] * DK + offs_k[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
    k = tl.load(k_ptr + base_qk + offs_t[:, None] * DK + offs_k[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
    v = tl.load(v_ptr + base_v + offs_t[:, None] * DV + offs_v[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
    ig = tl.load(i_ptr + base_if + offs_t, mask=mask_t, other=-1e9).to(tl.float32)
    fg = tl.load(f_ptr + base_if + offs_t, mask=mask_t, other=0.0).to(tl.float32)
    dh = tl.load(dout_ptr + base_v + offs_t[:, None] * DV + offs_v[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)

    neg_fg = -fg
    f_log = -tl.where(neg_fg > 20.0, neg_fg, tl.log(1.0 + tl.exp(neg_fg)))
    f_log = tl.where(mask_t, f_log, 0.0)
    f_cum = tl.cumsum(f_log, axis=0)

    m_inter = f_cum + m0
    causal = offs_c[:, None] >= offs_c[None, :]
    log_w = tl.where(causal & mask_t[None, :], f_cum[:, None] - f_cum[None, :] + ig[None, :], -1e9)
    m_t = tl.maximum(m_inter, tl.max(log_w, axis=1))

    q_scaled = (q * scale).to(tl.float32)
    q_in = q_scaled.to(in_dtype)
    k_in = k.to(in_dtype)
    v_in = v.to(in_dtype)

    inter_scale = tl.exp(m_inter - m_t)
    h_inter = tl.dot(q_in, C0.to(in_dtype)) * inter_scale[:, None]
    n_inter = tl.sum(q_scaled * n0[None, :], axis=1) * inter_scale

    D_mat = tl.where(causal & mask_t[None, :], tl.exp(log_w - m_t[:, None]), 0.0)
    qk = tl.dot(q_in, tl.trans(k_in))
    S_mat = qk * D_mat
    h_intra = tl.dot(S_mat.to(in_dtype), v_in)
    n_intra = tl.sum(S_mat, axis=1)

    h_num = h_inter + h_intra
    qn = n_inter + n_intra
    exp_neg_mt = tl.exp(-m_t)
    use_qn = tl.abs(qn) >= exp_neg_mt
    h_denom = tl.maximum(tl.abs(qn), exp_neg_mt) + eps
    h_out = h_num / h_denom[:, None]

    d_h_num = tl.where(mask_t[:, None], dh / h_denom[:, None], 0.0)
    d_denom = tl.where(mask_t, -tl.sum(dh * h_out, axis=1) / h_denom, 0.0)
    d_qn = tl.where(use_qn, d_denom * tl.where(qn >= 0.0, 1.0, -1.0), 0.0)

    d_h_num_in = d_h_num.to(in_dtype)
    d_S = tl.dot(d_h_num_in, tl.trans(v_in)) + d_qn[:, None]
    d_S = tl.where(causal & mask_t[:, None] & mask_t[None, :], d_S, 0.0)
    d_v_intra = tl.dot(tl.trans(S_mat.to(in_dtype)), d_h_num_in)
    d_qk_in = (d_S * D_mat).to(in_dtype)
    d_q_intra = tl.dot(d_qk_in, k_in) * scale
    d_k_intra = tl.dot(tl.trans(d_qk_in), q_in)

    d_h_inter_sc = (d_h_num * inter_scale[:, None]).to(in_dtype)
    d_q_inter = (tl.dot(d_h_inter_sc, tl.trans(C0.to(in_dtype))) + (d_qn * inter_scale)[:, None] * n0[None, :]) * scale
    d_m_inter_h = tl.sum(d_h_num * h_inter, axis=1) + d_qn * n_inter

    f_total = tl.sum(f_log, axis=0)
    log_w_end = tl.where(mask_t, f_total - f_cum + ig, -1e9)
    m_end_inter = f_total + m0
    m_new = tl.maximum(m_end_inter, tl.max(log_w_end, axis=0))
    c_decay = tl.exp(m_end_inter - m_new)
    kw = tl.where(mask_t, tl.exp(log_w_end - m_new), 0.0)

    dC_in = dC.to(in_dtype)
    d_v_state = tl.dot((k * kw[:, None]).to(in_dtype), dC_in)
    d_k_scaled = tl.dot(v_in, tl.trans(dC_in)) + dn[None, :]
    d_k_state = d_k_scaled * kw[:, None]
    d_log_w_end = tl.where(mask_t, tl.sum(k * d_k_state, axis=1), 0.0)
    d_c_dec = (tl.sum(dC * C0) + tl.sum(dn * n0)) * c_decay

    d_log_w = d_S * S_mat
    d_ig = tl.sum(d_log_w, axis=0) + d_log_w_end
    d_f_cum = tl.sum(d_log_w, axis=1) - tl.sum(d_log_w, axis=0) + d_m_inter_h - d_log_w_end
    d_f_tot = tl.sum(d_log_w_end, axis=0) + d_c_dec
    d_f_log = tl.sum(d_f_cum, axis=0) - tl.cumsum(d_f_cum, axis=0) + d_f_cum + d_f_tot
    d_fg = d_f_log * tl.sigmoid(neg_fg)

    tl.store(dq_ptr + base_qk + offs_t[:, None] * DK + offs_k[None, :], (d_q_intra + d_q_inter).to(in_dtype), mask=mask_t[:, None])
    tl.store(dk_ptr + base_qk + offs_t[:, None] * DK + offs_k[None, :], (d_k_intra + d_k_state).to(in_dtype), mask=mask_t[:, None])
    tl.store(dv_ptr + base_v + offs_t[:, None] * DV + offs_v[None, :], (d_v_intra + d_v_state).to(in_dtype), mask=mask_t[:, None])
    tl.store(di_ptr + base_if + offs_t, d_ig.to(in_dtype), mask=mask_t)
    tl.store(df_ptr + base_if + offs_t, d_fg.to(in_dtype), mask=mask_t)


def xlstm_mlstm_forward_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    igate: torch.Tensor,
    fgate: torch.Tensor,
    cstate: torch.Tensor | None = None,
    nstate: torch.Tensor | None = None,
    mstate: torch.Tensor | None = None,
    eps: float = 1e-6,
    return_last_states: bool = False,
):
    B, H, L, DK = q.shape
    DV = v.shape[-1]
    out = torch.empty((B, H, L, DV), device=q.device, dtype=q.dtype)

    has_state = cstate is not None
    c0 = cstate.contiguous() if has_state else torch.empty(1, device=q.device, dtype=torch.float32)
    n0 = nstate.contiguous() if has_state else torch.empty(1, device=q.device, dtype=torch.float32)
    m0 = mstate.contiguous() if has_state else torch.empty(1, device=q.device, dtype=torch.float32)

    ct = torch.empty((B, H, DK, DV), device=q.device, dtype=torch.float32) if return_last_states else torch.empty(1, device=q.device, dtype=torch.float32)
    nt = torch.empty((B, H, DK), device=q.device, dtype=torch.float32) if return_last_states else torch.empty(1, device=q.device, dtype=torch.float32)
    mt = torch.empty((B, H, 1), device=q.device, dtype=torch.float32) if return_last_states else torch.empty(1, device=q.device, dtype=torch.float32)
    dummy = torch.empty(1, device=q.device, dtype=torch.float32)

    _mlstm_chunked_fwd_kernel[(B * H,)](
        q.contiguous(), k.contiguous(), v.contiguous(),
        igate.contiguous(), fgate.contiguous(),
        c0, n0, m0, out, ct, nt, mt, dummy, dummy, dummy,
        B, H, L, DK=DK, DV=DV,
        scale=1.0 / math.sqrt(DK),
        eps=eps,
        HAS_STATE=has_state,
        SAVE_STATE=return_last_states,
        SAVE_CHUNK_STATES=False,
        CHUNK_SIZE=64,
        num_warps=4,
        num_stages=2,
    )
    if return_last_states:
        return out, (ct, nt, mt)
    return out


def _launch_train_fwd(q, k, v, igate, fgate, eps: float):
    B, H, L, DK = q.shape
    DV = v.shape[-1]
    CHUNK_SIZE = 32
    nc = triton.cdiv(L, CHUNK_SIZE)
    out = torch.empty((B, H, L, DV), device=q.device, dtype=q.dtype)
    c_hist = torch.empty((B * H, nc, DK, DV), device=q.device, dtype=torch.float32)
    n_hist = torch.empty((B * H, nc, DK), device=q.device, dtype=torch.float32)
    m_hist = torch.empty((B * H, nc), device=q.device, dtype=torch.float32)
    dummy = torch.empty(1, device=q.device, dtype=torch.float32)
    _mlstm_chunked_fwd_kernel[(B * H,)](
        q.contiguous(), k.contiguous(), v.contiguous(),
        igate.contiguous(), fgate.contiguous(),
        dummy, dummy, dummy, out, dummy, dummy, dummy,
        c_hist, n_hist, m_hist,
        B, H, L, DK=DK, DV=DV,
        scale=1.0 / math.sqrt(DK),
        eps=eps,
        HAS_STATE=False,
        SAVE_STATE=False,
        SAVE_CHUNK_STATES=True,
        CHUNK_SIZE=CHUNK_SIZE,
        num_warps=4,
        num_stages=2,
    )
    return out, c_hist, n_hist, m_hist


def _launch_train_bwd(q, k, v, igate, fgate, grad_out, c_hist, n_hist, m_hist, eps: float):
    B, H, L, DK = q.shape
    DV = v.shape[-1]
    CHUNK_SIZE = 32
    nc = triton.cdiv(L, CHUNK_SIZE)
    dc_hist = torch.empty_like(c_hist)
    dn_hist = torch.empty_like(n_hist)
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    di = torch.empty_like(igate)
    df = torch.empty_like(fgate)

    qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
    ic, fc, goc = igate.contiguous(), fgate.contiguous(), grad_out.contiguous()
    scale = 1.0 / math.sqrt(DK)

    _mlstm_bwd_dstate_kernel[(B * H,)](
        qc, kc, vc, ic, fc, goc,
        c_hist, n_hist, m_hist, dc_hist, dn_hist,
        B, H, L, DK=DK, DV=DV, scale=scale, eps=eps,
        CHUNK_SIZE=CHUNK_SIZE, num_warps=4, num_stages=1,
    )
    _mlstm_bwd_dqkv_kernel[(B * H, nc)](
        qc, kc, vc, ic, fc, goc,
        c_hist, n_hist, m_hist, dc_hist, dn_hist,
        dq, dk, dv, di, df,
        B, H, L, DK=DK, DV=DV, scale=scale, eps=eps,
        CHUNK_SIZE=CHUNK_SIZE, num_warps=4, num_stages=1,
    )
    return dq, dk, dv, di, df


class _xLSTMMlstmFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, igate, fgate, eps):
        out, c_hist, n_hist, m_hist = _launch_train_fwd(q, k, v, igate, fgate, eps)
        ctx.save_for_backward(q, k, v, igate, fgate, c_hist, n_hist, m_hist)
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, igate, fgate, c_hist, n_hist, m_hist = ctx.saved_tensors
        dq, dk, dv, di, df = _launch_train_bwd(q, k, v, igate, fgate, grad_output, c_hist, n_hist, m_hist, ctx.eps)
        return dq, dk, dv, di, df, None


def xlstm_mlstm_training(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    igate: torch.Tensor,
    fgate: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Mode.TRAINING: Fused Triton forward + fused Triton backward (all 5 grads)."""
    return _xLSTMMlstmFunction.apply(q, k, v, igate, fgate, eps)


@torch.library.custom_op("kernel_factory::xlstm_mlstm_fwd", mutates_args=())
def _xlstm_mlstm_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    igate: torch.Tensor,
    fgate: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return xlstm_mlstm_forward_triton(q, k, v, igate, fgate, eps=eps, return_last_states=False)


@_xlstm_mlstm_fwd_op.register_fake
def _xlstm_mlstm_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    igate: torch.Tensor,
    fgate: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return v.new_empty(v.shape)


def xlstm_mlstm_compile(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    igate: torch.Tensor,
    fgate: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    return _xlstm_mlstm_fwd_op(q, k, v, igate, fgate, eps)


__all__ = [
    "xlstm_mlstm_forward_triton",
    "xlstm_mlstm_training",
    "xlstm_mlstm_compile",
]
