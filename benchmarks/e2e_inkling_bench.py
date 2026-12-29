"""End-to-End Benchmark: 8-Layer Inkling-2 Relative-Attention Transformer Stack on L4.

Compares Eager PyTorch (real cuBLAS QKV/O + real cuBLAS SwiGLU MLP + eager Relative Attention w/ Sinks)
against Kernelized (fused_inkling_relative_attention).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kernels" / "fused_inkling_relative_attention" / "torch-ext"))
sys.path.insert(0, str(ROOT / "kernels" / "fused_inkling_relative_attention"))

from fused_inkling_relative_attention import (
    fused_inkling_relative_attention_inference,
    fused_inkling_relative_attention_training,
)
from reference import reference_forward as ref_inkling_attn


class InklingBlock(nn.Module):
    def __init__(self, d_model: int = 2048, n_heads: int = 16, d_ff: int = 5632, use_kernels: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_kernels = use_kernels

        self.norm1 = nn.RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.rel_proj = nn.Linear(d_model, n_heads, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.register_buffer("slopes", torch.linspace(0.01, 0.25, n_heads, dtype=torch.float32))
        self.sink_logits = nn.Parameter(torch.zeros(n_heads))

        self.norm2 = nn.RMSNorm(d_model)
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        rel_bias = self.rel_proj(h).transpose(1, 2)  # [B, H, L]

        if self.use_kernels:
            fn = fused_inkling_relative_attention_training if self.training else fused_inkling_relative_attention_inference
            attn = fn(q, k, v, rel_bias, self.slopes, self.sink_logits)
        else:
            attn = ref_inkling_attn(q, k, v, rel_bias, self.slopes, self.sink_logits)

        x = x + self.o_proj(attn.transpose(1, 2).reshape(B, L, D))

        h2 = self.norm2(x)
        g, u = self.gate_up(h2).chunk(2, dim=-1)
        x = x + self.down(F.silu(g) * u)
        return x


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
    n_layers = 6
    eager = nn.Sequential(*[InklingBlock(2048, 16, 5632, use_kernels=False) for _ in range(n_layers)]).to(device=device, dtype=dtype)
    kern = nn.Sequential(*[InklingBlock(2048, 16, 5632, use_kernels=True) for _ in range(n_layers)]).to(device=device, dtype=dtype)

    x_inf = torch.randn((2, 2048, 2048), device=device, dtype=dtype)
    eager.eval()
    kern.eval()
    with torch.no_grad():
        e_inf = time_cold(lambda: eager(x_inf))
        k_inf = time_cold(lambda: kern(x_inf))

    x_tr = torch.randn((2, 1024, 2048), device=device, dtype=dtype)
    dy = torch.randn_like(x_tr) * 0.01
    eager.train()
    kern.train()

    def run_tr(model):
        model.zero_grad(set_to_none=True)
        xt = x_tr.detach().requires_grad_(True)
        model(xt).backward(dy)

    e_tr = time_cold(lambda: run_tr(eager), warmup=2, iters=5)
    k_tr = time_cold(lambda: run_tr(kern), warmup=2, iters=5)

    print(
        json.dumps(
            {
                "model": "Inkling-2 6-Layer Relative-Attention Stack (real cuBLAS QKV/MLP + Relative Attn w/ Sinks)",
                "gpu": torch.cuda.get_device_name(0),
                "dtype": "bfloat16",
                "prefill_B2_L2048": {
                    "eager_ms": round(e_inf, 2),
                    "kernelized_ms": round(k_inf, 2),
                    "e2e_speedup": round(e_inf / k_inf, 2),
                },
                "training_B2_L1024_fwd_bwd": {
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
