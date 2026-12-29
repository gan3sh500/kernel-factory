"""End-to-End Benchmark: 8-Layer MoE Transformer Stack (DeepSeek-V3 / Ergo / Qwen3-MoE) on L4.

Compares Eager PyTorch (real cuBLAS attention projections + SDPA + Python 128-expert MoE loop)
against Kernelized (fused_grouped_topk_router + fused_moe_grouped_gemm + fused_moe_permute +
fused_ergo_squared_relu_norm + fused_ergo_gated_residual).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
for k in [
    "fused_grouped_topk_router",
    "fused_moe_grouped_gemm",
    "fused_moe_permute",
    "fused_ergo_squared_relu_norm",
    "fused_ergo_gated_residual",
]:
    sys.path.insert(0, str(ROOT / "kernels" / k / "torch-ext"))

from fused_ergo_gated_residual import fused_ergo_gated_residual_inference, fused_ergo_gated_residual_training
from fused_ergo_squared_relu_norm import fused_ergo_squared_relu_norm_inference, fused_ergo_squared_relu_norm_training
from fused_grouped_topk_router import fused_grouped_topk_router_inference, fused_grouped_topk_router_training
from fused_moe_grouped_gemm import fused_moe_grouped_gemm_inference, fused_moe_grouped_gemm_training
from fused_moe_permute import fused_moe_permute_inference, fused_moe_permute_training


class MoEBlock(nn.Module):
    def __init__(self, d_model: int = 1024, d_ff: int = 512, n_experts: int = 128, top_k: int = 6, use_kernels: bool = False):
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.use_kernels = use_kernels

        # Attention projections (real cuBLAS)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_norm_w = nn.Parameter(torch.ones(d_model))
        self.attn_gate = nn.Parameter(torch.zeros(d_model))

        # Router + 128 MoE experts
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.router_bias = nn.Parameter(torch.zeros(n_experts))
        self.w_up = nn.Parameter(torch.randn(n_experts, d_ff, d_model) * (d_model ** -0.5))
        self.w_down = nn.Parameter(torch.randn(n_experts, d_model, d_ff) * (d_ff ** -0.5))
        self.exp_norm_w = nn.Parameter(torch.ones(d_ff))
        self.mlp_norm_w = nn.Parameter(torch.ones(d_model))
        self.mlp_gate = nn.Parameter(torch.zeros(d_model))

    def forward(self, res_fp32: torch.Tensor) -> torch.Tensor:
        B, L, D = res_fp32.shape
        x = res_fp32.to(self.qkv.weight.dtype)

        # 1. Attention (real cuBLAS + Flash SDPA)
        qkv = self.qkv(x).view(B, L, 3, 16, D // 16)
        q, k, v = qkv.unbind(dim=2)
        attn_out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        ).transpose(1, 2).reshape(B, L, D)
        attn_out = self.o_proj(attn_out)

        if self.use_kernels:
            fn_res = fused_ergo_gated_residual_training if self.training else fused_ergo_gated_residual_inference
            res_fp32 = fn_res(attn_out, res_fp32, self.attn_norm_w, self.attn_gate)
        else:
            af = attn_out.float()
            rstd = torch.rsqrt(af.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            res_fp32 = res_fp32 + torch.sigmoid(self.attn_gate.float()) * (af * rstd * self.attn_norm_w.float())

        # 2. MoE Layer (Router -> Permute -> 128 Experts -> Unpermute -> Gated FP32 Residual)
        h = res_fp32.to(self.qkv.weight.dtype).view(-1, D)  # [N, D]
        N = h.shape[0]
        logits = self.router(h)

        if self.use_kernels:
            fn_r = fused_grouped_topk_router_training if self.training else fused_grouped_topk_router_inference
            fn_g = fused_moe_grouped_gemm_training if self.training else fused_moe_grouped_gemm_inference
            fn_act = fused_ergo_squared_relu_norm_training if self.training else fused_ergo_squared_relu_norm_inference
            fn_u = fused_moe_permute_training if self.training else fused_moe_permute_inference
            fn_res = fused_ergo_gated_residual_training if self.training else fused_ergo_gated_residual_inference

            topk_ids, topk_w = fn_r(logits, self.router_bias, self.top_k, 8, 4, 1.0)
            flat_ids = topk_ids.reshape(-1)
            sorted_pos = torch.argsort(flat_ids, stable=True)
            inv_perm = torch.empty_like(sorted_pos)
            inv_perm[sorted_pos] = torch.arange(N * self.top_k, device=h.device, dtype=sorted_pos.dtype)
            inv_perm = inv_perm.view(N, self.top_k).to(torch.int32)

            counts = torch.bincount(flat_ids, minlength=self.n_experts).to(torch.int32)
            offsets = torch.zeros(self.n_experts + 1, device=h.device, dtype=torch.int32)
            offsets[1:] = torch.cumsum(counts, dim=0)
            max_m = int(counts.max().item())

            tok_idx = sorted_pos // self.top_k
            x_perm = h.index_select(0, tok_idx)
            mid = fn_g(x_perm, self.w_up, offsets, max_m)
            mid = fn_act(mid, self.exp_norm_w)
            exp_out = fn_g(mid, self.w_down, offsets, max_m)
            mlp_out = fn_u(exp_out, inv_perm, topk_w).view(B, L, D)
            res_fp32 = fn_res(mlp_out, res_fp32, self.mlp_norm_w, self.mlp_gate)
        else:
            scores = torch.sigmoid(logits.float())
            scores_b = scores + self.router_bias.float()
            g_scores = scores_b.view(N, 8, self.n_experts // 8)
            g_top2 = g_scores.topk(2, dim=-1).values.sum(dim=-1)
            g_idx = g_top2.topk(4, dim=-1).indices
            g_mask = torch.zeros_like(g_top2, dtype=torch.bool).scatter_(1, g_idx, True)
            masked = scores_b.masked_fill(~g_mask.unsqueeze(-1).expand(-1, -1, self.n_experts // 8).reshape(N, self.n_experts), -1e9)
            topk_ids = masked.topk(self.top_k, dim=-1).indices
            topk_w = scores.gather(1, topk_ids)
            topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)).to(h.dtype)

            # Standard Hugging Face transformers eager Python loop over experts
            mlp_out = torch.zeros_like(h)
            for e in range(self.n_experts):
                idx_tok, idx_k = torch.where(topk_ids == e)
                if idx_tok.numel() == 0:
                    continue
                xe = h[idx_tok]
                mid = F.linear(xe, self.w_up[e])
                a = torch.relu(mid.float())
                sq = a * a
                rstd = torch.rsqrt(sq.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                mid = (sq * rstd * self.exp_norm_w.float()).to(h.dtype)
                ye = F.linear(mid, self.w_down[e])
                mlp_out.index_add_(0, idx_tok, ye * topk_w[idx_tok, idx_k].unsqueeze(-1))

            mf = mlp_out.view(B, L, D).float()
            rstd = torch.rsqrt(mf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            res_fp32 = res_fp32 + torch.sigmoid(self.mlp_gate.float()) * (mf * rstd * self.mlp_norm_w.float())

        return res_fp32


def time_cold(fn, warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    l2 = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()
    s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        l2.zero_()
        s[i].record()
        fn()
        e[i].record()
    torch.cuda.synchronize()
    t = sorted(a.elapsed_time(b) for a, b in zip(s, e))
    return t[len(t) // 2]


def main() -> int:
    device = "cuda"
    dtype = torch.bfloat16
    n_layers = 4
    B, L, D = 2, 512, 1024

    eager_stack = nn.Sequential(*[MoEBlock(D, 512, 128, 6, use_kernels=False) for _ in range(n_layers)]).to(device=device, dtype=dtype)
    kern_stack = nn.Sequential(*[MoEBlock(D, 512, 128, 6, use_kernels=True) for _ in range(n_layers)]).to(device=device, dtype=dtype)

    x_inf = torch.randn((B, L, D), device=device, dtype=torch.float32)
    eager_stack.eval()
    kern_stack.eval()
    with torch.no_grad():
        e_inf = time_cold(lambda: eager_stack(x_inf))
        k_inf = time_cold(lambda: kern_stack(x_inf))

    eager_stack.train()
    kern_stack.train()
    dy = torch.randn_like(x_inf) * 0.01

    def run_tr(model):
        model.zero_grad(set_to_none=True)
        xt = x_inf.detach().requires_grad_(True)
        model(xt).backward(dy)

    e_tr = time_cold(lambda: run_tr(eager_stack), warmup=2, iters=5)
    k_tr = time_cold(lambda: run_tr(kern_stack), warmup=2, iters=5)

    print(
        json.dumps(
            {
                "model": "Ergo / DeepSeek-V3 4-Layer 128-Expert MoE Stack (real cuBLAS Attn + 128e MoE)",
                "gpu": torch.cuda.get_device_name(0),
                "dtype": "bfloat16",
                "prefill_B2_L512": {
                    "eager_ms": round(e_inf, 2),
                    "kernelized_ms": round(k_inf, 2),
                    "e2e_speedup": round(e_inf / k_inf, 2),
                },
                "training_B2_L512_fwd_bwd": {
                    "eager_ms": round(e_tr, 2),
                    "kernelized_ms": round(k_tr, 2),
                    "e2e_speedup": round(e_tr / k_tr, 2),
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
