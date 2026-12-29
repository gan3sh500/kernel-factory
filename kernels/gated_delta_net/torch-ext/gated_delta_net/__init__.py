"""Fused Triton kernels for Gated DeltaNet recurrent linear attention (Inference, Training, Compile)."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4, num_stages=2),
            triton.Config({}, num_warps=8, num_stages=2),
        ],
        key=["D", "HAS_INIT_STATE", "STORE_FINAL_STATE", "SAVE_STATES"],
    )
    @triton.jit
    def _gated_delta_net_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        o_ptr,
        s_init_ptr,
        s_final_ptr,
        s_hist_ptr,
        L,
        stride_q_bh,
        stride_q_l,
        stride_g_bh,
        stride_s_bh,
        stride_sh_bh,
        stride_sh_l,
        D: tl.constexpr,
        HAS_INIT_STATE: tl.constexpr,
        STORE_FINAL_STATE: tl.constexpr,
        SAVE_STATES: tl.constexpr,
    ):
        bh = tl.program_id(0)
        offs = tl.arange(0, D)
        s_offs = offs[:, None] * D + offs[None, :]

        # Recurrent state S (D, D) lives entirely in SRAM/registers
        if HAS_INIT_STATE:
            S = tl.load(s_init_ptr + bh * stride_s_bh + s_offs).to(tl.float32)
        else:
            S = tl.zeros((D, D), dtype=tl.float32)

        q_base = q_ptr + bh * stride_q_bh
        k_base = k_ptr + bh * stride_q_bh
        v_base = v_ptr + bh * stride_q_bh
        o_base = o_ptr + bh * stride_q_bh
        g_base = g_ptr + bh * stride_g_bh
        b_base = beta_ptr + bh * stride_g_bh

        if SAVE_STATES:
            sh_base = s_hist_ptr + bh * stride_sh_bh

        for t in range(L):
            if SAVE_STATES:
                tl.store(sh_base + t * stride_sh_l + s_offs, S)

            alpha = tl.exp(tl.load(g_base + t).to(tl.float32))
            beta = tl.load(b_base + t).to(tl.float32)
            k_t = tl.load(k_base + t * stride_q_l + offs, eviction_policy="evict_first").to(tl.float32)
            v_t = tl.load(v_base + t * stride_q_l + offs, eviction_policy="evict_first").to(tl.float32)
            q_t = tl.load(q_base + t * stride_q_l + offs, eviction_policy="evict_first").to(tl.float32)

            S = alpha * S
            v_hat = tl.sum(S * k_t[:, None], axis=0)
            delta = beta * (v_t - v_hat)
            S = S + k_t[:, None] * delta[None, :]
            o_t = tl.sum(S * q_t[:, None], axis=0)

            tl.store(o_base + t * stride_q_l + offs, o_t)

        if STORE_FINAL_STATE:
            tl.store(s_final_ptr + bh * stride_s_bh + s_offs, S)

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4, num_stages=2),
            triton.Config({}, num_warps=8, num_stages=2),
        ],
        key=["D"],
    )
    @triton.jit
    def _gated_delta_net_bwd_kernel(
        do_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        s_hist_ptr,
        dq_ptr,
        dk_ptr,
        dv_ptr,
        dg_ptr,
        dbeta_ptr,
        L,
        stride_q_bh,
        stride_q_l,
        stride_g_bh,
        stride_sh_bh,
        stride_sh_l,
        D: tl.constexpr,
    ):
        bh = tl.program_id(0)
        offs = tl.arange(0, D)
        s_offs = offs[:, None] * D + offs[None, :]

        dS = tl.zeros((D, D), dtype=tl.float32)

        do_base = do_ptr + bh * stride_q_bh
        q_base = q_ptr + bh * stride_q_bh
        k_base = k_ptr + bh * stride_q_bh
        v_base = v_ptr + bh * stride_q_bh
        dq_base = dq_ptr + bh * stride_q_bh
        dk_base = dk_ptr + bh * stride_q_bh
        dv_base = dv_ptr + bh * stride_q_bh
        g_base = g_ptr + bh * stride_g_bh
        b_base = beta_ptr + bh * stride_g_bh
        dg_base = dg_ptr + bh * stride_g_bh
        db_base = dbeta_ptr + bh * stride_g_bh
        sh_base = s_hist_ptr + bh * stride_sh_bh

        for step in range(L):
            t = L - 1 - step
            S_prev = tl.load(sh_base + t * stride_sh_l + s_offs, eviction_policy="evict_first")
            alpha = tl.exp(tl.load(g_base + t).to(tl.float32))
            beta = tl.load(b_base + t).to(tl.float32)

            k_t = tl.load(k_base + t * stride_q_l + offs, eviction_policy="evict_first").to(tl.float32)
            v_t = tl.load(v_base + t * stride_q_l + offs, eviction_policy="evict_first").to(tl.float32)
            q_t = tl.load(q_base + t * stride_q_l + offs, eviction_policy="evict_first").to(tl.float32)
            do_t = tl.load(do_base + t * stride_q_l + offs, eviction_policy="evict_first").to(tl.float32)

            S_decayed = alpha * S_prev
            v_hat = tl.sum(S_decayed * k_t[:, None], axis=0)
            err = v_t - v_hat
            delta = beta * err
            S_t = S_decayed + k_t[:, None] * delta[None, :]

            # Output gradient contribution
            dq_t = tl.sum(S_t * do_t[None, :], axis=1)
            dS = dS + q_t[:, None] * do_t[None, :]

            # Update rule backward
            ddelta = tl.sum(dS * k_t[:, None], axis=0)
            dk_t = tl.sum(dS * delta[None, :], axis=1)
            dbeta_t = tl.sum(ddelta * err, axis=0)
            dv_t = beta * ddelta
            dv_hat = -beta * ddelta

            dk_t = dk_t + tl.sum(S_decayed * dv_hat[None, :], axis=1)
            dS_decayed = dS + k_t[:, None] * dv_hat[None, :]
            dg_t = alpha * tl.sum(dS_decayed * S_prev)
            dS = alpha * dS_decayed

            tl.store(dq_base + t * stride_q_l + offs, dq_t)
            tl.store(dk_base + t * stride_q_l + offs, dk_t)
            tl.store(dv_base + t * stride_q_l + offs, dv_t)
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


def _triton_forward(
    q,
    k,
    v,
    g,
    beta,
    save_states: bool,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
):
    B, H, L, D = q.shape
    BH = B * H
    q_3d = q.contiguous().view(BH, L, D)
    k_3d = k.contiguous().view(BH, L, D)
    v_3d = v.contiguous().view(BH, L, D)
    g_2d = g.contiguous().view(BH, L)
    b_2d = beta.contiguous().view(BH, L)
    o_3d = torch.empty_like(q_3d)

    has_init = initial_state is not None
    s_init = initial_state.contiguous().view(BH, D, D) if has_init else q_3d
    s_final = (
        torch.empty((BH, D, D), device=q.device, dtype=torch.float32)
        if return_final_state
        else q_3d
    )
    s_hist = (
        torch.empty((BH, L, D, D), device=q.device, dtype=torch.float32)
        if save_states
        else q_3d
    )

    grid = (BH,)
    _gated_delta_net_fwd_kernel[grid](
        q_3d,
        k_3d,
        v_3d,
        g_2d,
        b_2d,
        o_3d,
        s_init,
        s_final,
        s_hist,
        L,
        q_3d.stride(0),
        q_3d.stride(1),
        g_2d.stride(0),
        s_init.stride(0) if has_init else (s_final.stride(0) if return_final_state else 0),
        s_hist.stride(0) if save_states else 0,
        s_hist.stride(1) if save_states else 0,
        D=D,
        HAS_INIT_STATE=has_init,
        STORE_FINAL_STATE=return_final_state,
        SAVE_STATES=save_states,
    )
    final_out = s_final.view(B, H, D, D) if return_final_state else None
    return o_3d.view_as(q), (s_hist if save_states else None), final_out


# 1. INFERENCE MODE
def gated_delta_net_inference(
    q,
    k,
    v,
    g,
    beta,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
):
    if not HAS_TRITON or not q.is_cuda:
        o = _pytorch_fallback(q, k, v, g, beta)
        return (o, None) if return_final_state else o
    o, _, final_s = _triton_forward(
        q,
        k,
        v,
        g,
        beta,
        save_states=False,
        initial_state=initial_state,
        return_final_state=return_final_state,
    )
    return (o, final_s) if return_final_state else o


# 2. TRAINING MODE
class _GatedDeltaNetFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta):
        o, s_hist, _ = _triton_forward(q, k, v, g, beta, save_states=True)
        ctx.save_for_backward(q, k, v, g, beta, s_hist)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, g, beta, s_hist = ctx.saved_tensors
        B, H, L, D = q.shape
        BH = B * H

        do_3d = do.contiguous().view(BH, L, D)
        q_3d = q.contiguous().view(BH, L, D)
        k_3d = k.contiguous().view(BH, L, D)
        v_3d = v.contiguous().view(BH, L, D)
        g_2d = g.contiguous().view(BH, L)
        b_2d = beta.contiguous().view(BH, L)

        dq_3d = torch.empty_like(q_3d)
        dk_3d = torch.empty_like(k_3d)
        dv_3d = torch.empty_like(v_3d)
        dg_2d = torch.empty_like(g_2d)
        db_2d = torch.empty_like(b_2d)

        grid = (BH,)
        _gated_delta_net_bwd_kernel[grid](
            do_3d,
            q_3d,
            k_3d,
            v_3d,
            g_2d,
            b_2d,
            s_hist,
            dq_3d,
            dk_3d,
            dv_3d,
            dg_2d,
            db_2d,
            L,
            q_3d.stride(0),
            q_3d.stride(1),
            g_2d.stride(0),
            s_hist.stride(0),
            s_hist.stride(1),
            D=D,
        )
        return (
            dq_3d.view_as(q),
            dk_3d.view_as(k),
            dv_3d.view_as(v),
            dg_2d.view_as(g),
            db_2d.view_as(beta),
        )


def gated_delta_net_training(q, k, v, g, beta):
    if not HAS_TRITON or not q.is_cuda:
        return _pytorch_fallback(q, k, v, g, beta)
    return _GatedDeltaNetFn.apply(q, k, v, g, beta)


# 3. COMPILE MODE
if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::gated_delta_net", mutates_args=())
    def _compile_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        return gated_delta_net_inference(q, k, v, g, beta)

    @_compile_op.register_fake
    def _compile_op_fake(q, k, v, g, beta):
        return torch.empty_like(q)


def gated_delta_net_compile(q, k, v, g, beta):
    if hasattr(torch.library, "custom_op"):
        return _compile_op(q, k, v, g, beta)
    return gated_delta_net_inference(q, k, v, g, beta)


gated_delta_net = gated_delta_net_inference
