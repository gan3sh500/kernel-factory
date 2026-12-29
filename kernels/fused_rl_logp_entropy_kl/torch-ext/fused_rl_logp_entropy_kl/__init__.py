"""Fused Triton RL Log-Prob + Entropy + Schulman KL over Huge Vocabs (Zero [N, V] HBM Intermediates) - 3 Modes."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_V": 1024}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_V": 2048}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_V": 4096}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_V": 8192}, num_warps=8, num_stages=2),
        ],
        key=["V"],
    )
    @triton.jit
    def _rl_logp_ent_kl_fwd_kernel(
        logits_ptr,
        targets_ptr,
        ref_logp_ptr,
        logp_ptr,
        ent_ptr,
        kl_ptr,
        lse_ptr,
        V,
        stride_row,
        inv_temp,
        SAVE_LSE: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_ptr = logits_ptr + row * stride_row

        # Single streaming online pass over V: track m, l = sum exp(x - m), s_x = sum x * exp(x - m)
        # Entropy = log(l) + m - s_x / l = lse - E_p[x]
        m = tl.full((), float("-inf"), dtype=tl.float32)
        l = tl.zeros((), dtype=tl.float32)
        s_x = tl.zeros((), dtype=tl.float32)

        for v_start in range(0, V, BLOCK_V):
            offs = v_start + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(
                row_ptr + offs,
                mask=mask,
                other=float("-inf"),
                eviction_policy="evict_first",
            ).to(tl.float32) * inv_temp
            m_blk = tl.max(x, axis=0)
            m_new = tl.maximum(m, m_blk)
            alpha = tl.exp(m - m_new)
            e = tl.where(mask, tl.exp(x - m_new), 0.0)
            l = l * alpha + tl.sum(e, axis=0)
            s_x = s_x * alpha + tl.sum(tl.where(mask, x * e, 0.0), axis=0)
            m = m_new

        lse = m + tl.log(l)
        ent = lse - (s_x / l)

        tgt = tl.load(targets_ptr + row)
        x_tgt = tl.load(row_ptr + tgt).to(tl.float32) * inv_temp
        logp = x_tgt - lse

        ref_lp = tl.load(ref_logp_ptr + row).to(tl.float32)
        diff = ref_lp - logp
        diff_c = tl.minimum(tl.maximum(diff, -20.0), 20.0)
        kl = tl.exp(diff_c) - diff - 1.0

        tl.store(logp_ptr + row, logp)
        tl.store(ent_ptr + row, ent)
        tl.store(kl_ptr + row, kl)
        if SAVE_LSE:
            tl.store(lse_ptr + row, lse)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_V": 1024}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_V": 2048}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_V": 4096}, num_warps=8, num_stages=2),
        ],
        key=["V"],
    )
    @triton.jit
    def _rl_logp_ent_kl_bwd_kernel(
        logits_ptr,
        targets_ptr,
        ref_logp_ptr,
        logp_ptr,
        ent_ptr,
        lse_ptr,
        dlogp_ptr,
        dent_ptr,
        dkl_ptr,
        dlogits_ptr,
        V,
        stride_row,
        inv_temp,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_ptr = logits_ptr + row * stride_row
        drow_ptr = dlogits_ptr + row * stride_row

        tgt = tl.load(targets_ptr + row)
        lse = tl.load(lse_ptr + row)
        ent = tl.load(ent_ptr + row)
        logp = tl.load(logp_ptr + row)
        ref_lp = tl.load(ref_logp_ptr + row).to(tl.float32)

        d_lp = tl.load(dlogp_ptr + row).to(tl.float32)
        d_ent = tl.load(dent_ptr + row).to(tl.float32)
        d_kl = tl.load(dkl_ptr + row).to(tl.float32)

        # Combine d_kl into effective d_logp: d(kl)/d(logp) = 1 - exp(clamp(ref - logp))
        diff = ref_lp - logp
        dkl_dlp = tl.where((diff >= -20.0) & (diff <= 20.0), 1.0 - tl.exp(diff), 1.0)
        eff_dlp = d_lp + d_kl * dkl_dlp

        # For each v:
        # d(logp_tgt)/dx_v = (1_{v==tgt} - p_v) * inv_temp
        # d(ent)/dx_v      = -p_v * (log p_v + ent) * inv_temp
        for v_start in range(0, V, BLOCK_V):
            offs = v_start + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(
                row_ptr + offs,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32) * inv_temp
            lp_v = x - lse
            p_v = tl.exp(lp_v)
            is_tgt = offs == tgt
            g_lp = tl.where(is_tgt, 1.0 - p_v, -p_v)
            g_ent = -p_v * (lp_v + ent)
            dx = (eff_dlp * g_lp + d_ent * g_ent) * inv_temp
            tl.store(drow_ptr + offs, dx, mask=mask)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(logits: torch.Tensor, targets: torch.Tensor, ref_logp: torch.Tensor, temperature: float = 1.0):
    scaled = logits.float() / temperature
    log_probs = F.log_softmax(scaled, dim=-1)
    probs = log_probs.exp()
    logp = log_probs.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1)
    entropy = -(probs * log_probs).sum(dim=-1)
    diff = ref_logp.float() - logp
    kl = torch.exp(diff.clamp(-20.0, 20.0)) - diff - 1.0
    return logp, entropy, kl


def fused_rl_logp_entropy_kl_inference(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ref_logp: torch.Tensor,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not HAS_TRITON or not logits.is_cuda:
        return _pytorch_fallback(logits, targets, ref_logp, temperature)
    logits_c = logits.contiguous()
    orig_shape = logits_c.shape[:-1]
    V = logits_c.shape[-1]
    l2d = logits_c.view(-1, V)
    N = l2d.shape[0]
    t_c = targets.contiguous().view(-1)
    r_c = ref_logp.contiguous().view(-1)

    logp = torch.empty((N,), device=logits_c.device, dtype=torch.float32)
    ent = torch.empty((N,), device=logits_c.device, dtype=torch.float32)
    kl = torch.empty((N,), device=logits_c.device, dtype=torch.float32)
    dummy = torch.empty(1, device=logits_c.device, dtype=torch.float32)
    _rl_logp_ent_kl_fwd_kernel[(N,)](
        l2d, t_c, r_c, logp, ent, kl, dummy, V, l2d.stride(0), 1.0 / temperature, SAVE_LSE=False
    )
    return logp.view(orig_shape), ent.view(orig_shape), kl.view(orig_shape)


class _FusedRLLogpEntKLFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets, ref_logp, temperature: float):
        logits_c = logits.contiguous()
        orig_shape = logits_c.shape[:-1]
        V = logits_c.shape[-1]
        l2d = logits_c.view(-1, V)
        N = l2d.shape[0]
        t_c = targets.contiguous().view(-1)
        r_c = ref_logp.contiguous().view(-1)

        logp = torch.empty((N,), device=logits_c.device, dtype=torch.float32)
        ent = torch.empty((N,), device=logits_c.device, dtype=torch.float32)
        kl = torch.empty((N,), device=logits_c.device, dtype=torch.float32)
        lse = torch.empty((N,), device=logits_c.device, dtype=torch.float32)
        _rl_logp_ent_kl_fwd_kernel[(N,)](
            l2d, t_c, r_c, logp, ent, kl, lse, V, l2d.stride(0), 1.0 / temperature, SAVE_LSE=True
        )
        ctx.save_for_backward(l2d, t_c, r_c, logp, ent, lse)
        ctx.orig_shape = logits_c.shape
        ctx.inv_temp = 1.0 / temperature
        return logp.view(orig_shape), ent.view(orig_shape), kl.view(orig_shape)

    @staticmethod
    def backward(ctx, dlogp, dent, dkl):
        l2d, t_c, r_c, logp, ent, lse = ctx.saved_tensors
        N, V = l2d.shape
        dlogits = torch.empty_like(l2d)
        _rl_logp_ent_kl_bwd_kernel[(N,)](
            l2d,
            t_c,
            r_c,
            logp,
            ent,
            lse,
            dlogp.contiguous().view(-1),
            dent.contiguous().view(-1),
            dkl.contiguous().view(-1),
            dlogits,
            V,
            l2d.stride(0),
            ctx.inv_temp,
        )
        return dlogits.view(ctx.orig_shape), None, None, None


def fused_rl_logp_entropy_kl_training(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ref_logp: torch.Tensor,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not HAS_TRITON or not logits.is_cuda:
        return _pytorch_fallback(logits, targets, ref_logp, temperature)
    return _FusedRLLogpEntKLFn.apply(logits, targets, ref_logp, temperature)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("kernel_factory::fused_rl_logp_entropy_kl", mutates_args=())
    def _compile_op(
        logits: torch.Tensor,
        targets: torch.Tensor,
        ref_logp: torch.Tensor,
        temperature: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return fused_rl_logp_entropy_kl_inference(logits, targets, ref_logp, temperature)

    @_compile_op.register_fake
    def _compile_op_fake(logits, targets, ref_logp, temperature):
        s = logits.shape[:-1]
        return (
            torch.empty(s, device=logits.device, dtype=torch.float32),
            torch.empty(s, device=logits.device, dtype=torch.float32),
            torch.empty(s, device=logits.device, dtype=torch.float32),
        )


def fused_rl_logp_entropy_kl_compile(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ref_logp: torch.Tensor,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if hasattr(torch.library, "custom_op"):
        return _compile_op(logits, targets, ref_logp, temperature)
    return fused_rl_logp_entropy_kl_inference(logits, targets, ref_logp, temperature)


fused_rl_logp_entropy_kl = fused_rl_logp_entropy_kl_inference
