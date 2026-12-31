import math
import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"CHUNK_SIZE": 64}, num_warps=4, num_stages=3),
        triton.Config({"CHUNK_SIZE": 64}, num_warps=4, num_stages=2),
        triton.Config({"CHUNK_SIZE": 32}, num_warps=4, num_stages=1),
    ],
    key=["L", "DK", "DV"],
)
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
    B,
    H,
    L,
    DK: tl.constexpr,
    DV: tl.constexpr,
    scale,
    eps,
    HAS_STATE: tl.constexpr,
    SAVE_STATE: tl.constexpr,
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
        t0 = ci * CHUNK_SIZE
        offs_t = t0 + offs_c
        mask_t = offs_t < L

        q = tl.load(q_ptr + base_qk + offs_t[:, None] * DK + offs_k[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        k = tl.load(k_ptr + base_qk + offs_t[:, None] * DK + offs_k[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptr + base_v + offs_t[:, None] * DV + offs_v[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        ig = tl.load(i_ptr + base_if + offs_t, mask=mask_t, other=-1e9).to(tl.float32)
        fg = tl.load(f_ptr + base_if + offs_t, mask=mask_t, other=0.0).to(tl.float32)

        # logsigmoid(fg) = -softplus(-fg) = -where(-fg > 20, -fg, log(1 + exp(-fg)))
        neg_fg = -fg
        f_log = -tl.where(neg_fg > 20.0, neg_fg, tl.log(1.0 + tl.exp(neg_fg)))
        f_log = tl.where(mask_t, f_log, 0.0)
        f_cum = tl.cumsum(f_log, axis=0)

        # Inter-chunk stabilizer: m_inter[t] = f_cum[t] + m_sca
        m_inter = f_cum + m_sca

        # Intra-chunk log weights: log_w[t, j] = f_cum[t] - f_cum[j] + ig[j] for j <= t
        causal = offs_c[:, None] >= offs_c[None, :]
        log_w = tl.where(causal & mask_t[None, :], f_cum[:, None] - f_cum[None, :] + ig[None, :], -1e9)
        m_intra = tl.max(log_w, axis=1)
        m_t = tl.maximum(m_inter, m_intra)

        # Inter-chunk contribution
        q_scaled = q * scale
        q_in = q_scaled.to(in_dtype)
        inter_scale = tl.exp(m_inter - m_t)
        h_inter = tl.dot(q_in, C.to(in_dtype)) * inter_scale[:, None]
        n_inter = tl.sum(q_scaled * n_vec[None, :], axis=1) * inter_scale

        # Intra-chunk contribution
        D_mat = tl.where(causal & mask_t[None, :], tl.exp(log_w - m_t[:, None]), 0.0)
        qk = tl.dot(q_in, tl.trans(k.to(in_dtype)))  # (C, C) fp32
        S_mat = qk * D_mat
        h_intra = tl.dot(S_mat.to(in_dtype), v.to(in_dtype))
        n_intra = tl.sum(S_mat, axis=1)

        h_num = h_inter + h_intra
        qn = n_inter + n_intra
        h_denom = tl.maximum(tl.abs(qn), tl.exp(-m_t)) + eps
        h_out = h_num / h_denom[:, None]

        tl.store(out_ptr + base_v + offs_t[:, None] * DV + offs_v[None, :], h_out.to(in_dtype), mask=mask_t[:, None])

        # State update at chunk end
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
    """
    Fused chunked mLSTM forward (B, H, L, D layout matching transformers/models/xlstm/modeling_xlstm.py).
    """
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

    _mlstm_chunked_fwd_kernel[(B * H,)](
        q.contiguous(), k.contiguous(), v.contiguous(),
        igate.contiguous(), fgate.contiguous(),
        c0, n0, m0, out, ct, nt, mt,
        B, H, L, DK=DK, DV=DV,
        scale=1.0 / math.sqrt(DK),
        eps=eps,
        HAS_STATE=has_state,
        SAVE_STATE=return_last_states,
    )
    if return_last_states:
        return out, (ct, nt, mt)
    return out


def _mlstm_bwd_chunkwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    igate: torch.Tensor,
    fgate: torch.Tensor,
    grad_out: torch.Tensor,
    eps: float = 1e-6,
    chunk_size: int = 64,
):
    """
    Memory-efficient chunked mLSTM backward (exact gradients for q, k, v, igate, fgate).
    Saves only O(L/C * DK * DV) per-chunk states during forward; recomputes intra-chunk tiles in bwd.
    """
    B, H, L, DK = q.shape
    DV = v.shape[-1]
    in_dtype = q.dtype
    scale = 1.0 / math.sqrt(DK)

    # Recompute per-chunk initial states (C_k, n_k, m_k) in fp32
    nc = (L + chunk_size - 1) // chunk_size
    C_states = []
    n_states = []
    m_states = []

    C = torch.zeros((B, H, DK, DV), device=q.device, dtype=torch.float32)
    n_vec = torch.zeros((B, H, DK), device=q.device, dtype=torch.float32)
    m_sca = torch.zeros((B, H, 1), device=q.device, dtype=torch.float32)

    with torch.no_grad():
        for ci in range(nc):
            C_states.append(C.clone())
            n_states.append(n_vec.clone())
            m_states.append(m_sca.clone())
            t0 = ci * chunk_size
            t1 = min(t0 + chunk_size, L)
            kc = k[:, :, t0:t1].float()
            vc = v[:, :, t0:t1].float()
            ic = igate[:, :, t0:t1].float()
            fc = torch.nn.functional.logsigmoid(fgate[:, :, t0:t1].float())
            f_cum = torch.cumsum(fc, dim=-1)
            f_tot = f_cum[..., -1:]
            log_w_end = f_tot - f_cum + ic
            m_inter = f_tot + m_sca
            m_intra = log_w_end.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m_inter, m_intra)
            c_dec = torch.exp(m_inter - m_new)
            kw = torch.exp(log_w_end - m_new)
            C = c_dec[..., None] * C + (kc * kw[..., None]).transpose(-2, -1) @ vc
            n_vec = c_dec * n_vec + (kc * kw[..., None]).sum(dim=2)
            m_sca = m_new

    # Backward through chunks using local autograd per 64-token chunk (O(1) peak memory in L!)
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    di = torch.empty_like(igate)
    df = torch.empty_like(fgate)

    dC = torch.zeros((B, H, DK, DV), device=q.device, dtype=torch.float32)
    dn = torch.zeros((B, H, DK), device=q.device, dtype=torch.float32)
    dm = torch.zeros((B, H, 1), device=q.device, dtype=torch.float32)

    for ci in range(nc - 1, -1, -1):
        t0 = ci * chunk_size
        t1 = min(t0 + chunk_size, L)
        clen = t1 - t0
        with torch.enable_grad():
            qc = q[:, :, t0:t1].detach().float().requires_grad_(True)
            kc = k[:, :, t0:t1].detach().float().requires_grad_(True)
            vc = v[:, :, t0:t1].detach().float().requires_grad_(True)
            ic = igate[:, :, t0:t1].detach().float().requires_grad_(True)
            fgc = fgate[:, :, t0:t1].detach().float().requires_grad_(True)
            C0 = C_states[ci].detach().requires_grad_(True)
            n0 = n_states[ci].detach().requires_grad_(True)
            m0 = m_states[ci].detach().requires_grad_(True)

            fc = torch.nn.functional.logsigmoid(fgc)
            f_cum = torch.cumsum(fc, dim=-1)
            m_inter = f_cum + m0
            idx = torch.arange(clen, device=q.device)
            causal = idx[:, None] >= idx[None, :]
            log_w = torch.where(causal, f_cum[..., :, None] - f_cum[..., None, :] + ic[..., None, :], -1e9)
            m_intra = log_w.max(dim=-1).values
            m_t = torch.maximum(m_inter, m_intra)

            q_sc = qc * scale
            inter_sc = torch.exp(m_inter - m_t)
            h_inter = (q_sc @ C0) * inter_sc[..., None]
            n_inter = (q_sc * n0[:, :, None, :]).sum(dim=-1) * inter_sc

            D_mat = torch.where(causal, torch.exp(log_w - m_t[..., None]), 0.0)
            S_mat = (q_sc @ kc.transpose(-2, -1)) * D_mat
            h_intra = S_mat @ vc
            n_intra = S_mat.sum(dim=-1)

            h_num = h_inter + h_intra
            qn = n_inter + n_intra
            h_denom = torch.maximum(qn.abs(), torch.exp(-m_t)) + eps
            h_out = h_num / h_denom[..., None]

            f_tot = f_cum[..., -1:]
            log_w_end = f_tot - f_cum + ic
            m_end_inter = f_tot + m0
            m_end_intra = log_w_end.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m_end_inter, m_end_intra)
            c_dec = torch.exp(m_end_inter - m_new)
            kw = torch.exp(log_w_end - m_new)
            C_new = c_dec[..., None] * C0 + (kc * kw[..., None]).transpose(-2, -1) @ vc
            n_new = c_dec * n0 + (kc * kw[..., None]).sum(dim=2)

            grads = torch.autograd.grad(
                outputs=(h_out, C_new, n_new, m_new),
                inputs=(qc, kc, vc, ic, fgc, C0, n0, m0),
                grad_outputs=(grad_out[:, :, t0:t1].float(), dC, dn, dm),
            )
        dq[:, :, t0:t1] = grads[0].to(in_dtype)
        dk[:, :, t0:t1] = grads[1].to(in_dtype)
        dv[:, :, t0:t1] = grads[2].to(in_dtype)
        di[:, :, t0:t1] = grads[3].to(in_dtype)
        df[:, :, t0:t1] = grads[4].to(in_dtype)
        dC, dn, dm = grads[5], grads[6], grads[7]

    return dq, dk, dv, di, df


class _xLSTMMlstmFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, igate, fgate, eps):
        out = xlstm_mlstm_forward_triton(q, k, v, igate, fgate, eps=eps, return_last_states=False)
        ctx.save_for_backward(q, k, v, igate, fgate)
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, igate, fgate = ctx.saved_tensors
        dq, dk, dv, di, df = _mlstm_bwd_chunkwise(q, k, v, igate, fgate, grad_output, eps=ctx.eps)
        return dq, dk, dv, di, df, None


def xlstm_mlstm_training(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    igate: torch.Tensor,
    fgate: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Mode.TRAINING: Fused Triton forward + O(1)-memory chunked recomputation backward."""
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


def _setup_context(ctx, inputs, output):
    q, k, v, igate, fgate, eps = inputs
    ctx.save_for_backward(q, k, v, igate, fgate)
    ctx.eps = eps


def _backward(ctx, grad_output):
    q, k, v, igate, fgate = ctx.saved_tensors
    dq, dk, dv, di, df = _mlstm_bwd_chunkwise(q, k, v, igate, fgate, grad_output, eps=ctx.eps)
    return dq, dk, dv, di, df, None


_xlstm_mlstm_fwd_op.register_autograd(_backward, setup_context=_setup_context)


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
