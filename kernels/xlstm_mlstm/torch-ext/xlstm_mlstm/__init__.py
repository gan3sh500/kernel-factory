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
    mt_tok_ptr,
    denom_tok_ptr,
    qn_tok_ptr,
    stride_qb, stride_qh, stride_ql, stride_qd,
    stride_kb, stride_kh, stride_kl, stride_kd,
    stride_vb, stride_vh, stride_vl, stride_vd,
    stride_ib, stride_ih, stride_il,
    stride_fb, stride_fh, stride_fl,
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
    Exact chunked mLSTM forward kernel (supports arbitrary strides — zero .contiguous() copies!).
    When SAVE_CHUNK_STATES=True, also saves per-token (m_t, h_denom, qn) (0.37 MB/layer)
    so backward needs zero forward-output recomputation (FlashAttention L-vector trick).
    """
    pid_bh = tl.program_id(0)
    b = pid_bh // H
    h = pid_bh % H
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

    base_q = b * stride_qb + h * stride_qh
    base_k = b * stride_kb + h * stride_kh
    base_v = b * stride_vb + h * stride_vh
    base_i = b * stride_ib + h * stride_ih
    base_f = b * stride_fb + h * stride_fh
    base_out = pid_bh * L * DV
    base_tok = pid_bh * L

    num_chunks = tl.cdiv(L, CHUNK_SIZE)
    for ci in range(num_chunks):
        if SAVE_CHUNK_STATES:
            hist_idx = pid_bh * num_chunks + ci
            tl.store(c_hist_ptr + hist_idx * DK * DV + offs_k[:, None] * DV + offs_v[None, :], C.to(in_dtype))
            tl.store(n_hist_ptr + hist_idx * DK + offs_k, n_vec)
            tl.store(m_hist_ptr + hist_idx, m_sca)

        t0 = ci * CHUNK_SIZE
        offs_t = t0 + offs_c
        mask_t = offs_t < L

        q = tl.load(q_ptr + base_q + offs_t[:, None] * stride_ql + offs_k[None, :] * stride_qd, mask=mask_t[:, None], other=0.0).to(tl.float32)
        k = tl.load(k_ptr + base_k + offs_t[:, None] * stride_kl + offs_k[None, :] * stride_kd, mask=mask_t[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptr + base_v + offs_t[:, None] * stride_vl + offs_v[None, :] * stride_vd, mask=mask_t[:, None], other=0.0).to(tl.float32)
        ig = tl.load(i_ptr + base_i + offs_t * stride_il, mask=mask_t, other=-1e9).to(tl.float32)
        fg = tl.load(f_ptr + base_f + offs_t * stride_fl, mask=mask_t, other=0.0).to(tl.float32)

        neg_fg = -fg
        f_log = -tl.where(neg_fg > 20.0, neg_fg, tl.log(1.0 + tl.exp(neg_fg)))
        f_log = tl.where(mask_t, f_log, 0.0)
        f_cum = tl.cumsum(f_log, axis=0)

        m_inter = f_cum + m_sca
        causal = offs_c[:, None] >= offs_c[None, :]
        log_w = tl.where(causal & mask_t[None, :], f_cum[:, None] - f_cum[None, :] + ig[None, :], -1e9)
        m_t = tl.maximum(m_inter, tl.max(log_w, axis=1))

        q_scaled = (q * scale).to(tl.float32)
        q_in = q_scaled.to(in_dtype)
        inter_scale = tl.exp(m_inter - m_t)
        h_inter = tl.dot(q_in, C.to(in_dtype)) * inter_scale[:, None]
        n_inter = tl.sum(q_scaled * n_vec[None, :], axis=1) * inter_scale

        D_mat = tl.where(causal & mask_t[None, :], tl.exp(log_w - m_t[:, None]), 0.0)
        S_mat = tl.dot(q_in, tl.trans(k.to(in_dtype))) * D_mat
        h_intra = tl.dot(S_mat.to(in_dtype), v.to(in_dtype))
        n_intra = tl.sum(S_mat, axis=1)

        h_num = h_inter + h_intra
        qn = n_inter + n_intra
        h_denom = tl.maximum(tl.abs(qn), tl.exp(-m_t)) + eps
        h_out = h_num / h_denom[:, None]

        tl.store(out_ptr + base_out + offs_t[:, None] * DV + offs_v[None, :], h_out.to(in_dtype), mask=mask_t[:, None])
        if SAVE_CHUNK_STATES:
            tl.store(mt_tok_ptr + base_tok + offs_t, m_t, mask=mask_t)
            tl.store(denom_tok_ptr + base_tok + offs_t, h_denom, mask=mask_t)
            tl.store(qn_tok_ptr + base_tok + offs_t, qn, mask=mask_t)

        f_total = tl.sum(f_log, axis=0)
        log_w_end = tl.where(mask_t, f_total - f_cum + ig, -1e9)
        m_end_inter = f_total + m_sca
        m_new = tl.maximum(m_end_inter, tl.max(log_w_end, axis=0))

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
def _mlstm_bwd_dstate_fast_kernel(
    q_ptr,
    i_ptr,
    f_ptr,
    out_ptr,
    dout_ptr,
    m_hist_ptr,
    mt_tok_ptr,
    denom_tok_ptr,
    qn_tok_ptr,
    dc_hist_ptr,
    dn_hist_ptr,
    stride_qb, stride_qh, stride_ql, stride_qd,
    stride_ib, stride_ih, stride_il,
    stride_fb, stride_fh, stride_fl,
    stride_dob, stride_doh, stride_dol, stride_dod,
    B,
    H,
    L,
    DK: tl.constexpr,
    DV: tl.constexpr,
    scale,
    CHUNK_SIZE: tl.constexpr,
):
    """
    Ultra-lean Stage 1 backward: ONLY 1 tl.dot per chunk (zero k/v/C0 loads, zero S_mat recompute!).
    Produces per-chunk incoming (dC_hist[ci], dn_hist[ci]) for 512-block parallel Stage 2.
    """
    pid_bh = tl.program_id(0)
    b = pid_bh // H
    h = pid_bh % H
    in_dtype = q_ptr.dtype.element_ty

    offs_c = tl.arange(0, CHUNK_SIZE)
    offs_k = tl.arange(0, DK)
    offs_v = tl.arange(0, DV)

    base_q = b * stride_qb + h * stride_qh
    base_i = b * stride_ib + h * stride_ih
    base_f = b * stride_fb + h * stride_fh
    base_do = b * stride_dob + h * stride_doh
    base_out = pid_bh * L * DV
    base_tok = pid_bh * L

    dC = tl.zeros((DK, DV), dtype=tl.float32)
    dn = tl.zeros((DK,), dtype=tl.float32)

    num_chunks = tl.cdiv(L, CHUNK_SIZE)
    for rev_ci in range(num_chunks):
        ci = num_chunks - 1 - rev_ci
        hist_idx = pid_bh * num_chunks + ci

        tl.store(dc_hist_ptr + hist_idx * DK * DV + offs_k[:, None] * DV + offs_v[None, :], dC.to(in_dtype))
        tl.store(dn_hist_ptr + hist_idx * DK + offs_k, dn)

        if ci > 0:
            m0 = tl.load(m_hist_ptr + hist_idx).to(tl.float32)
            t0 = ci * CHUNK_SIZE
            offs_t = t0 + offs_c
            mask_t = offs_t < L

            q = tl.load(q_ptr + base_q + offs_t[:, None] * stride_ql + offs_k[None, :] * stride_qd, mask=mask_t[:, None], other=0.0).to(tl.float32)
            h_out = tl.load(out_ptr + base_out + offs_t[:, None] * DV + offs_v[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
            dh = tl.load(dout_ptr + base_do + offs_t[:, None] * stride_dol + offs_v[None, :] * stride_dod, mask=mask_t[:, None], other=0.0).to(tl.float32)
            ig = tl.load(i_ptr + base_i + offs_t * stride_il, mask=mask_t, other=-1e9).to(tl.float32)
            fg = tl.load(f_ptr + base_f + offs_t * stride_fl, mask=mask_t, other=0.0).to(tl.float32)
            m_t = tl.load(mt_tok_ptr + base_tok + offs_t, mask=mask_t, other=0.0).to(tl.float32)
            h_denom = tl.load(denom_tok_ptr + base_tok + offs_t, mask=mask_t, other=1.0).to(tl.float32)
            qn = tl.load(qn_tok_ptr + base_tok + offs_t, mask=mask_t, other=0.0).to(tl.float32)

            neg_fg = -fg
            f_log = -tl.where(neg_fg > 20.0, neg_fg, tl.log(1.0 + tl.exp(neg_fg)))
            f_log = tl.where(mask_t, f_log, 0.0)
            f_cum = tl.cumsum(f_log, axis=0)
            inter_scale = tl.exp(f_cum + m0 - m_t)

            use_qn = tl.abs(qn) >= tl.exp(-m_t)
            d_h_num = tl.where(mask_t[:, None], dh / h_denom[:, None], 0.0)
            d_denom = tl.where(mask_t, -tl.sum(dh * h_out, axis=1) / h_denom, 0.0)
            d_qn = tl.where(use_qn, d_denom * tl.where(qn >= 0.0, 1.0, -1.0), 0.0)

            q_scaled = (q * scale).to(tl.float32)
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
def _mlstm_bwd_dv_ds_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    i_ptr,
    f_ptr,
    out_ptr,
    dout_ptr,
    dc_hist_ptr,
    m_hist_ptr,
    mt_tok_ptr,
    denom_tok_ptr,
    qn_tok_ptr,
    dv_ptr,
    ds_buf_ptr,
    dhnum_buf_ptr,
    dqn_buf_ptr,
    stride_qb, stride_qh, stride_ql, stride_qd,
    stride_kb, stride_kh, stride_kl, stride_kd,
    stride_vb, stride_vh, stride_vl, stride_vd,
    stride_ib, stride_ih, stride_il,
    stride_fb, stride_fh, stride_fl,
    stride_dob, stride_doh, stride_dol, stride_dod,
    B,
    H,
    L,
    DK: tl.constexpr,
    DV: tl.constexpr,
    scale,
    CHUNK_SIZE: tl.constexpr,
):
    """
    Zero-spill Stage 2a (512 blocks, only 4 tl.dots): computes dv + intermediate (d_S, d_h_num, d_qn).
    """
    pid_bh = tl.program_id(0)
    ci = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    in_dtype = q_ptr.dtype.element_ty

    offs_c = tl.arange(0, CHUNK_SIZE)
    offs_k = tl.arange(0, DK)
    offs_v = tl.arange(0, DV)

    base_q = b * stride_qb + h * stride_qh
    base_k = b * stride_kb + h * stride_kh
    base_v = b * stride_vb + h * stride_vh
    base_i = b * stride_ib + h * stride_ih
    base_f = b * stride_fb + h * stride_fh
    base_do = b * stride_dob + h * stride_doh
    base_out = pid_bh * L * DV
    base_tok = pid_bh * L

    num_chunks = tl.cdiv(L, CHUNK_SIZE)
    hist_idx = pid_bh * num_chunks + ci

    m0 = tl.load(m_hist_ptr + hist_idx).to(tl.float32)
    dC_in = tl.load(dc_hist_ptr + hist_idx * DK * DV + offs_k[:, None] * DV + offs_v[None, :]).to(in_dtype)

    t0 = ci * CHUNK_SIZE
    offs_t = t0 + offs_c
    mask_t = offs_t < L

    q_raw = tl.load(q_ptr + base_q + offs_t[:, None] * stride_ql + offs_k[None, :] * stride_qd, mask=mask_t[:, None], other=0.0)
    k_in = tl.load(k_ptr + base_k + offs_t[:, None] * stride_kl + offs_k[None, :] * stride_kd, mask=mask_t[:, None], other=0.0)
    v_in = tl.load(v_ptr + base_v + offs_t[:, None] * stride_vl + offs_v[None, :] * stride_vd, mask=mask_t[:, None], other=0.0)
    h_out = tl.load(out_ptr + base_out + offs_t[:, None] * DV + offs_v[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
    dh_f = tl.load(dout_ptr + base_do + offs_t[:, None] * stride_dol + offs_v[None, :] * stride_dod, mask=mask_t[:, None], other=0.0).to(tl.float32)
    ig = tl.load(i_ptr + base_i + offs_t * stride_il, mask=mask_t, other=-1e9).to(tl.float32)
    fg = tl.load(f_ptr + base_f + offs_t * stride_fl, mask=mask_t, other=0.0).to(tl.float32)
    m_t = tl.load(mt_tok_ptr + base_tok + offs_t, mask=mask_t, other=0.0).to(tl.float32)
    h_denom = tl.load(denom_tok_ptr + base_tok + offs_t, mask=mask_t, other=1.0).to(tl.float32)
    qn = tl.load(qn_tok_ptr + base_tok + offs_t, mask=mask_t, other=0.0).to(tl.float32)

    neg_fg = -fg
    f_log = -tl.where(neg_fg > 20.0, neg_fg, tl.log(1.0 + tl.exp(neg_fg)))
    f_log = tl.where(mask_t, f_log, 0.0)
    f_cum = tl.cumsum(f_log, axis=0)

    causal = offs_c[:, None] >= offs_c[None, :]
    log_w = tl.where(causal & mask_t[None, :], f_cum[:, None] - f_cum[None, :] + ig[None, :], -1e9)
    D_mat = tl.where(causal & mask_t[None, :], tl.exp(log_w - m_t[:, None]), 0.0)

    q_in = (q_raw.to(tl.float32) * scale).to(in_dtype)
    S_mat = tl.dot(q_in, tl.trans(k_in)) * D_mat

    use_qn = tl.abs(qn) >= tl.exp(-m_t)
    d_h_num = tl.where(mask_t[:, None], dh_f / h_denom[:, None], 0.0)
    d_denom = tl.where(mask_t, -tl.sum(dh_f * h_out, axis=1) / h_denom, 0.0)
    d_qn = tl.where(use_qn, d_denom * tl.where(qn >= 0.0, 1.0, -1.0), 0.0)

    d_h_num_in = d_h_num.to(in_dtype)
    d_S = tl.dot(d_h_num_in, tl.trans(v_in)) + d_qn[:, None]
    d_S = tl.where(causal & mask_t[:, None] & mask_t[None, :], d_S, 0.0)
    d_v_intra = tl.dot(tl.trans(S_mat.to(in_dtype)), d_h_num_in)

    f_total = tl.sum(f_log, axis=0)
    log_w_end = tl.where(mask_t, f_total - f_cum + ig, -1e9)
    m_end_inter = f_total + m0
    m_new = tl.maximum(m_end_inter, tl.max(log_w_end, axis=0))
    kw = tl.where(mask_t, tl.exp(log_w_end - m_new), 0.0)
    d_v_state = tl.dot((k_in.to(tl.float32) * kw[:, None]).to(in_dtype), dC_in)

    tl.store(dv_ptr + base_out + offs_t[:, None] * DV + offs_v[None, :], (d_v_intra + d_v_state).to(in_dtype), mask=mask_t[:, None])
    tl.store(ds_buf_ptr + hist_idx * CHUNK_SIZE * CHUNK_SIZE + offs_c[:, None] * CHUNK_SIZE + offs_c[None, :], d_S.to(in_dtype))
    tl.store(dhnum_buf_ptr + base_out + offs_t[:, None] * DV + offs_v[None, :], d_h_num_in, mask=mask_t[:, None])
    tl.store(dqn_buf_ptr + base_tok + offs_t, d_qn, mask=mask_t)


@triton.jit
def _mlstm_bwd_dqk_dif_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    i_ptr,
    f_ptr,
    c_hist_ptr,
    n_hist_ptr,
    m_hist_ptr,
    dc_hist_ptr,
    dn_hist_ptr,
    mt_tok_ptr,
    ds_buf_ptr,
    dhnum_buf_ptr,
    dqn_buf_ptr,
    dq_ptr,
    dk_ptr,
    di_ptr,
    df_ptr,
    stride_qb, stride_qh, stride_ql, stride_qd,
    stride_kb, stride_kh, stride_kl, stride_kd,
    stride_vb, stride_vh, stride_vl, stride_vd,
    stride_ib, stride_ih, stride_il,
    stride_fb, stride_fh, stride_fl,
    B,
    H,
    L,
    DK: tl.constexpr,
    DV: tl.constexpr,
    scale,
    CHUNK_SIZE: tl.constexpr,
):
    """
    Zero-spill Stage 2b (512 blocks, only 5 tl.dots): computes dq, dk, di, df.
    """
    pid_bh = tl.program_id(0)
    ci = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    in_dtype = q_ptr.dtype.element_ty

    offs_c = tl.arange(0, CHUNK_SIZE)
    offs_k = tl.arange(0, DK)
    offs_v = tl.arange(0, DV)

    base_q = b * stride_qb + h * stride_qh
    base_k = b * stride_kb + h * stride_kh
    base_v = b * stride_vb + h * stride_vh
    base_i = b * stride_ib + h * stride_ih
    base_f = b * stride_fb + h * stride_fh
    base_out = pid_bh * L * DV
    base_tok = pid_bh * L

    num_chunks = tl.cdiv(L, CHUNK_SIZE)
    hist_idx = pid_bh * num_chunks + ci

    C0_in = tl.load(c_hist_ptr + hist_idx * DK * DV + offs_k[:, None] * DV + offs_v[None, :]).to(in_dtype)
    n0 = tl.load(n_hist_ptr + hist_idx * DK + offs_k).to(tl.float32)
    m0 = tl.load(m_hist_ptr + hist_idx).to(tl.float32)
    dC_in = tl.load(dc_hist_ptr + hist_idx * DK * DV + offs_k[:, None] * DV + offs_v[None, :]).to(in_dtype)
    dn = tl.load(dn_hist_ptr + hist_idx * DK + offs_k).to(tl.float32)

    t0 = ci * CHUNK_SIZE
    offs_t = t0 + offs_c
    mask_t = offs_t < L

    q_raw = tl.load(q_ptr + base_q + offs_t[:, None] * stride_ql + offs_k[None, :] * stride_qd, mask=mask_t[:, None], other=0.0)
    k_in = tl.load(k_ptr + base_k + offs_t[:, None] * stride_kl + offs_k[None, :] * stride_kd, mask=mask_t[:, None], other=0.0)
    v_in = tl.load(v_ptr + base_v + offs_t[:, None] * stride_vl + offs_v[None, :] * stride_vd, mask=mask_t[:, None], other=0.0)
    ig = tl.load(i_ptr + base_i + offs_t * stride_il, mask=mask_t, other=-1e9).to(tl.float32)
    fg = tl.load(f_ptr + base_f + offs_t * stride_fl, mask=mask_t, other=0.0).to(tl.float32)
    m_t = tl.load(mt_tok_ptr + base_tok + offs_t, mask=mask_t, other=0.0).to(tl.float32)
    d_S = tl.load(ds_buf_ptr + hist_idx * CHUNK_SIZE * CHUNK_SIZE + offs_c[:, None] * CHUNK_SIZE + offs_c[None, :]).to(tl.float32)
    d_h_num_in = tl.load(dhnum_buf_ptr + base_out + offs_t[:, None] * DV + offs_v[None, :], mask=mask_t[:, None], other=0.0)
    d_qn = tl.load(dqn_buf_ptr + base_tok + offs_t, mask=mask_t, other=0.0).to(tl.float32)

    neg_fg = -fg
    f_log = -tl.where(neg_fg > 20.0, neg_fg, tl.log(1.0 + tl.exp(neg_fg)))
    f_log = tl.where(mask_t, f_log, 0.0)
    f_cum = tl.cumsum(f_log, axis=0)

    m_inter = f_cum + m0
    inter_scale = tl.exp(m_inter - m_t)
    causal = offs_c[:, None] >= offs_c[None, :]
    log_w = tl.where(causal & mask_t[None, :], f_cum[:, None] - f_cum[None, :] + ig[None, :], -1e9)
    D_mat = tl.where(causal & mask_t[None, :], tl.exp(log_w - m_t[:, None]), 0.0)

    q_scaled = (q_raw.to(tl.float32) * scale).to(tl.float32)
    q_in = q_scaled.to(in_dtype)

    d_qk = d_S * D_mat
    d_qk_in = d_qk.to(in_dtype)
    d_q_intra = tl.dot(d_qk_in, k_in) * scale
    d_k_intra = tl.dot(tl.trans(d_qk_in), q_in)

    h_inter = tl.dot(q_in, C0_in) * inter_scale[:, None]
    n_inter = tl.sum(q_scaled * n0[None, :], axis=1) * inter_scale
    d_h_num = d_h_num_in.to(tl.float32)
    d_h_inter_sc = (d_h_num * inter_scale[:, None]).to(in_dtype)
    d_q_inter = (tl.dot(d_h_inter_sc, tl.trans(C0_in)) + (d_qn * inter_scale)[:, None] * n0[None, :]) * scale
    d_m_inter_h = tl.sum(d_h_num * h_inter, axis=1) + d_qn * n_inter

    f_total = tl.sum(f_log, axis=0)
    log_w_end = tl.where(mask_t, f_total - f_cum + ig, -1e9)
    m_end_inter = f_total + m0
    m_new = tl.maximum(m_end_inter, tl.max(log_w_end, axis=0))
    c_decay = tl.exp(m_end_inter - m_new)
    kw = tl.where(mask_t, tl.exp(log_w_end - m_new), 0.0)

    k_f = k_in.to(tl.float32)
    d_k_scaled = tl.dot(v_in, tl.trans(dC_in)) + dn[None, :]
    d_k_state = d_k_scaled * kw[:, None]
    d_log_w_end = tl.where(mask_t, tl.sum(k_f * d_k_state, axis=1), 0.0)
    d_c_dec = (tl.sum(dC_in.to(tl.float32) * C0_in.to(tl.float32)) + tl.sum(dn * n0)) * c_decay

    S_mat = tl.dot(q_in, tl.trans(k_in)) * D_mat
    d_log_w = d_S * S_mat
    d_ig = tl.sum(d_log_w, axis=0) + d_log_w_end
    d_f_cum = tl.sum(d_log_w, axis=1) - tl.sum(d_log_w, axis=0) + d_m_inter_h - d_log_w_end
    d_f_tot = tl.sum(d_log_w_end, axis=0) + d_c_dec
    d_f_log = tl.sum(d_f_cum, axis=0) - tl.cumsum(d_f_cum, axis=0) + d_f_cum + d_f_tot
    d_fg = d_f_log * tl.sigmoid(neg_fg)

    base_dqk = pid_bh * L * DK
    tl.store(dq_ptr + base_dqk + offs_t[:, None] * DK + offs_k[None, :], (d_q_intra + d_q_inter).to(in_dtype), mask=mask_t[:, None])
    tl.store(dk_ptr + base_dqk + offs_t[:, None] * DK + offs_k[None, :], (d_k_intra + d_k_state).to(in_dtype), mask=mask_t[:, None])
    tl.store(di_ptr + base_tok + offs_t, d_ig.to(in_dtype), mask=mask_t)
    tl.store(df_ptr + base_tok + offs_t, d_fg.to(in_dtype), mask=mask_t)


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
        q, k, v, igate, fgate,
        c0, n0, m0, out, ct, nt, mt, dummy, dummy, dummy, dummy, dummy, dummy,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        igate.stride(0), igate.stride(1), igate.stride(2),
        fgate.stride(0), fgate.stride(1), fgate.stride(2),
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
    CHUNK_SIZE = 64 if q.dtype in (torch.bfloat16, torch.float16) else 32
    nc = triton.cdiv(L, CHUNK_SIZE)
    out = torch.empty((B, H, L, DV), device=q.device, dtype=q.dtype)
    c_hist = torch.empty((B * H, nc, DK, DV), device=q.device, dtype=q.dtype)
    n_hist = torch.empty((B * H, nc, DK), device=q.device, dtype=torch.float32)
    m_hist = torch.empty((B * H, nc), device=q.device, dtype=torch.float32)
    mt_tok = torch.empty((B * H, L), device=q.device, dtype=torch.float32)
    denom_tok = torch.empty((B * H, L), device=q.device, dtype=torch.float32)
    qn_tok = torch.empty((B * H, L), device=q.device, dtype=torch.float32)
    dummy = torch.empty(1, device=q.device, dtype=torch.float32)
    _mlstm_chunked_fwd_kernel[(B * H,)](
        q, k, v, igate, fgate,
        dummy, dummy, dummy, out, dummy, dummy, dummy,
        c_hist, n_hist, m_hist, mt_tok, denom_tok, qn_tok,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        igate.stride(0), igate.stride(1), igate.stride(2),
        fgate.stride(0), fgate.stride(1), fgate.stride(2),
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
    return out, c_hist, n_hist, m_hist, mt_tok, denom_tok, qn_tok


def _launch_train_bwd(q, k, v, igate, fgate, out, grad_out, c_hist, n_hist, m_hist, mt_tok, denom_tok, qn_tok, eps: float):
    B, H, L, DK = q.shape
    DV = v.shape[-1]
    CHUNK_SIZE = 64 if q.dtype in (torch.bfloat16, torch.float16) else 32
    nc = triton.cdiv(L, CHUNK_SIZE)
    dc_hist = torch.empty_like(c_hist)
    dn_hist = torch.empty_like(n_hist)
    dq = q.new_empty(q.shape)
    dk = k.new_empty(k.shape)
    dv = v.new_empty(v.shape)
    di = igate.new_empty(igate.shape)
    df = fgate.new_empty(fgate.shape)
    scale = 1.0 / math.sqrt(DK)

    _mlstm_bwd_dstate_fast_kernel[(B * H,)](
        q, igate, fgate, out, grad_out,
        m_hist, mt_tok, denom_tok, qn_tok,
        dc_hist, dn_hist,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        igate.stride(0), igate.stride(1), igate.stride(2),
        fgate.stride(0), fgate.stride(1), fgate.stride(2),
        grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
        B, H, L, DK=DK, DV=DV, scale=scale,
        CHUNK_SIZE=CHUNK_SIZE, num_warps=4, num_stages=2,
    )
    ds_buf = torch.empty((B * H, nc, CHUNK_SIZE, CHUNK_SIZE), device=q.device, dtype=q.dtype)
    dhnum_buf = torch.empty((B * H, L, DV), device=q.device, dtype=q.dtype)
    dqn_buf = torch.empty((B * H, L), device=q.device, dtype=torch.float32)

    _mlstm_bwd_dv_ds_kernel[(B * H, nc)](
        q, k, v, igate, fgate, out, grad_out,
        dc_hist, m_hist, mt_tok, denom_tok, qn_tok,
        dv, ds_buf, dhnum_buf, dqn_buf,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        igate.stride(0), igate.stride(1), igate.stride(2),
        fgate.stride(0), fgate.stride(1), fgate.stride(2),
        grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
        B, H, L, DK=DK, DV=DV, scale=scale,
        CHUNK_SIZE=CHUNK_SIZE, num_warps=4, num_stages=2,
    )
    _mlstm_bwd_dqk_dif_kernel[(B * H, nc)](
        q, k, v, igate, fgate,
        c_hist, n_hist, m_hist, dc_hist, dn_hist,
        mt_tok, ds_buf, dhnum_buf, dqn_buf,
        dq, dk, di, df,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        igate.stride(0), igate.stride(1), igate.stride(2),
        fgate.stride(0), fgate.stride(1), fgate.stride(2),
        B, H, L, DK=DK, DV=DV, scale=scale,
        CHUNK_SIZE=CHUNK_SIZE, num_warps=4, num_stages=2,
    )
    return dq, dk, dv, di, df


class _xLSTMMlstmFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, igate, fgate, eps):
        out, c_hist, n_hist, m_hist, mt_tok, denom_tok, qn_tok = _launch_train_fwd(q, k, v, igate, fgate, eps)
        ctx.save_for_backward(q, k, v, igate, fgate, out, c_hist, n_hist, m_hist, mt_tok, denom_tok, qn_tok)
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, igate, fgate, out, c_hist, n_hist, m_hist, mt_tok, denom_tok, qn_tok = ctx.saved_tensors
        dq, dk, dv, di, df = _launch_train_bwd(
            q, k, v, igate, fgate, out, grad_output, c_hist, n_hist, m_hist, mt_tok, denom_tok, qn_tok, ctx.eps
        )
        return dq, dk, dv, di, df, None


def xlstm_mlstm_training(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    igate: torch.Tensor,
    fgate: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Mode.TRAINING: Fused Triton forward + 2-stage parallel FlashAttention-style backward."""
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


@torch.library.custom_op("kernel_factory::xlstm_mlstm_train_fwd", mutates_args=())
def _xlstm_mlstm_train_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    igate: torch.Tensor,
    fgate: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _launch_train_fwd(q, k, v, igate, fgate, eps)


@_xlstm_mlstm_train_fwd_op.register_fake
def _xlstm_mlstm_train_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    igate: torch.Tensor,
    fgate: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, L, DK = q.shape
    DV = v.shape[-1]
    CHUNK_SIZE = 64 if q.dtype in (torch.bfloat16, torch.float16) else 32
    nc = (L + CHUNK_SIZE - 1) // CHUNK_SIZE
    return (
        v.new_empty(v.shape),
        q.new_empty((B * H, nc, DK, DV)),
        q.new_empty((B * H, nc, DK), dtype=torch.float32),
        q.new_empty((B * H, nc), dtype=torch.float32),
        q.new_empty((B * H, L), dtype=torch.float32),
        q.new_empty((B * H, L), dtype=torch.float32),
        q.new_empty((B * H, L), dtype=torch.float32),
    )


@torch.library.custom_op("kernel_factory::xlstm_mlstm_train_bwd", mutates_args=())
def _xlstm_mlstm_train_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    igate: torch.Tensor,
    fgate: torch.Tensor,
    out: torch.Tensor,
    grad_out: torch.Tensor,
    c_hist: torch.Tensor,
    n_hist: torch.Tensor,
    m_hist: torch.Tensor,
    mt_tok: torch.Tensor,
    denom_tok: torch.Tensor,
    qn_tok: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _launch_train_bwd(q, k, v, igate, fgate, out, grad_out, c_hist, n_hist, m_hist, mt_tok, denom_tok, qn_tok, eps)


@_xlstm_mlstm_train_bwd_op.register_fake
def _xlstm_mlstm_train_bwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    igate: torch.Tensor,
    fgate: torch.Tensor,
    out: torch.Tensor,
    grad_out: torch.Tensor,
    c_hist: torch.Tensor,
    n_hist: torch.Tensor,
    m_hist: torch.Tensor,
    mt_tok: torch.Tensor,
    denom_tok: torch.Tensor,
    qn_tok: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        q.new_empty(q.shape),
        k.new_empty(k.shape),
        v.new_empty(v.shape),
        igate.new_empty(igate.shape),
        fgate.new_empty(fgate.shape),
    )


def _train_setup_context(ctx, inputs, output):
    q, k, v, igate, fgate, eps = inputs
    out, c_hist, n_hist, m_hist, mt_tok, denom_tok, qn_tok = output
    ctx.save_for_backward(q, k, v, igate, fgate, out, c_hist, n_hist, m_hist, mt_tok, denom_tok, qn_tok)
    ctx.eps = eps


def _train_backward(ctx, grad_out, *unused):
    q, k, v, igate, fgate, out, c_hist, n_hist, m_hist, mt_tok, denom_tok, qn_tok = ctx.saved_tensors
    dq, dk, dv, di, df = _xlstm_mlstm_train_bwd_op(
        q, k, v, igate, fgate, out, grad_out, c_hist, n_hist, m_hist, mt_tok, denom_tok, qn_tok, ctx.eps
    )
    return dq, dk, dv, di, df, None


_xlstm_mlstm_train_fwd_op.register_autograd(_train_backward, setup_context=_train_setup_context)


def xlstm_mlstm_compile(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    igate: torch.Tensor,
    fgate: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad or igate.requires_grad or fgate.requires_grad):
        return _xlstm_mlstm_train_fwd_op(q, k, v, igate, fgate, eps)[0]
    return _xlstm_mlstm_fwd_op(q, k, v, igate, fgate, eps)


__all__ = [
    "xlstm_mlstm_forward_triton",
    "xlstm_mlstm_training",
    "xlstm_mlstm_compile",
]
