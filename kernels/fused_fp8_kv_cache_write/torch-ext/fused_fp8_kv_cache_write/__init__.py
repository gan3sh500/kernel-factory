"""Fused Triton FP8 KV-Cache Quantize & Write (Halves Long-Context KV-Cache VRAM) - 3 Modes."""

from __future__ import annotations

import torch

FP8_MAX = 448.0

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=2, num_stages=1),
            triton.Config({}, num_warps=4, num_stages=2),
            triton.Config({}, num_warps=8, num_stages=2),
        ],
        key=["D"],
    )
    @triton.jit
    def _fp8_kv_cache_write_kernel(
        k_ptr,
        v_ptr,
        kc_ptr,
        vc_ptr,
        ks_ptr,
        vs_ptr,
        slots_ptr,
        stride_in_bh,
        stride_in_l,
        stride_c_bh,
        stride_c_l,
        stride_s_bh,
        D: tl.constexpr,
    ):
        bh = tl.program_id(0)
        l_idx = tl.program_id(1)
        slot = tl.load(slots_ptr + l_idx)

        offs_d = tl.arange(0, D)
        in_off = bh * stride_in_bh + l_idx * stride_in_l + offs_d
        c_off = bh * stride_c_bh + slot * stride_c_l + offs_d
        s_off = bh * stride_s_bh + slot

        k = tl.load(k_ptr + in_off, eviction_policy="evict_first").to(tl.float32)
        v = tl.load(v_ptr + in_off, eviction_policy="evict_first").to(tl.float32)

        ks = tl.maximum(tl.max(tl.abs(k), axis=0), 1e-12) / 448.0
        vs = tl.maximum(tl.max(tl.abs(v), axis=0), 1e-12) / 448.0

        kq = tl.minimum(tl.maximum(k / ks, -448.0), 448.0).to(tl.float8e4nv)
        vq = tl.minimum(tl.maximum(v / vs, -448.0), 448.0).to(tl.float8e4nv)

        tl.store(kc_ptr + c_off, kq)
        tl.store(vc_ptr + c_off, vq)
        tl.store(ks_ptr + s_off, ks)
        tl.store(vs_ptr + s_off, vs)

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _pytorch_fallback(k, v, k_cache, v_cache, k_scales, v_scales, slot_indices):
    kf, vf = k.float(), v.float()
    ks = kf.abs().amax(dim=-1).clamp(min=1e-12) / FP8_MAX
    vs = vf.abs().amax(dim=-1).clamp(min=1e-12) / FP8_MAX
    idx = slot_indices.long()
    k_cache[:, :, idx, :] = (kf / ks.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    v_cache[:, :, idx, :] = (vf / vs.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    k_scales[:, :, idx] = ks
    v_scales[:, :, idx] = vs
    return k_cache, v_cache, k_scales, v_scales


def fused_fp8_kv_cache_write_inference(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    slot_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not HAS_TRITON or not k.is_cuda:
        return _pytorch_fallback(k, v, k_cache, v_cache, k_scales, v_scales, slot_indices)
    k_c, v_c = k.contiguous(), v.contiguous()
    slots_c = slot_indices.contiguous()
    B, H, L_new, D = k_c.shape
    BH = B * H
    MAX_L = k_cache.shape[2]
    _fp8_kv_cache_write_kernel[(BH, L_new)](
        k_c.view(BH, L_new, D),
        v_c.view(BH, L_new, D),
        k_cache.view(BH, MAX_L, D),
        v_cache.view(BH, MAX_L, D),
        k_scales.view(BH, MAX_L),
        v_scales.view(BH, MAX_L),
        slots_c,
        L_new * D,
        D,
        MAX_L * D,
        D,
        MAX_L,
        D=D,
    )
    return k_cache, v_cache, k_scales, v_scales


def fused_fp8_kv_cache_write_training(k, v, k_cache, v_cache, k_scales, v_scales, slot_indices):
    # KV-cache write is an inference/rollout op
    return fused_fp8_kv_cache_write_inference(k, v, k_cache, v_cache, k_scales, v_scales, slot_indices)


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op(
        "kernel_factory::fused_fp8_kv_cache_write",
        mutates_args=("k_cache", "v_cache", "k_scales", "v_scales"),
    )
    def _compile_op(
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scales: torch.Tensor,
        v_scales: torch.Tensor,
        slot_indices: torch.Tensor,
    ) -> None:
        fused_fp8_kv_cache_write_inference(k, v, k_cache, v_cache, k_scales, v_scales, slot_indices)

    @_compile_op.register_fake
    def _compile_op_fake(k, v, k_cache, v_cache, k_scales, v_scales, slot_indices):
        return None


def fused_fp8_kv_cache_write_compile(k, v, k_cache, v_cache, k_scales, v_scales, slot_indices):
    if hasattr(torch.library, "custom_op"):
        _compile_op(k, v, k_cache, v_cache, k_scales, v_scales, slot_indices)
        return k_cache, v_cache, k_scales, v_scales
    return fused_fp8_kv_cache_write_inference(k, v, k_cache, v_cache, k_scales, v_scales, slot_indices)


fused_fp8_kv_cache_write = fused_fp8_kv_cache_write_inference
