"""End-to-end Qwen4-style 3:1 hybrid model benchmark (6 Gated DeltaNet + 2 QSA layers) on L4.

Includes real cuBLAS Q/K/V/O projections, SwiGLU MLPs, and RMSNorms so the measured
speedup reflects true end-to-end wall-clock time (Amdahl's Law included).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for k in [
    "fused_chunked_gated_delta_net",
    "gated_delta_net",
    "fused_block_sparse_attention",
    "fused_qk_norm_rope",
]:
    sys.path.insert(0, str(ROOT / "kernels" / k / "torch-ext"))

import torch
import torch.nn as nn
import torch.nn.functional as F

from fused_block_sparse_attention import (
    fused_block_sparse_attention_inference,
    fused_block_sparse_attention_training,
)
from fused_chunked_gated_delta_net import fused_chunked_gated_delta_net_inference
from fused_qk_norm_rope import fused_qk_norm_rope_inference, fused_qk_norm_rope_training
from gated_delta_net import gated_delta_net_training

def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_gdn_ref = _load_mod("gdn_ref", ROOT / "kernels" / "gated_delta_net" / "reference.py")
_bsa_ref = _load_mod("bsa_ref", ROOT / "kernels" / "fused_block_sparse_attention" / "reference.py")
_qkr_ref = _load_mod("qkr_ref", ROOT / "kernels" / "fused_qk_norm_rope" / "reference.py")

ref_gdn = _gdn_ref.reference_forward
ref_bsa = _bsa_ref.reference_forward
make_causal_block_indices = _bsa_ref.make_causal_block_indices
ref_qkr = _qkr_ref.reference_forward


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DeltaNetLayer(nn.Module):
    def __init__(self, hidden: int, n_heads: int, head_dim: int, inter: int, use_kernels: bool):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.use_kernels = use_kernels
        self.qkv = nn.Linear(hidden, 3 * n_heads * head_dim, bias=False)
        self.gb = nn.Linear(hidden, 2 * n_heads, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False)
        self.mlp = SwiGLUMLP(hidden, inter)

    def forward(self, x: torch.Tensor, training: bool = False) -> torch.Tensor:
        B, L, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = F.normalize(q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2), dim=-1)
        k = F.normalize(k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2), dim=-1)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        g_raw, b_raw = self.gb(x).chunk(2, dim=-1)
        g = -F.softplus(g_raw.transpose(1, 2)) * 0.2
        beta = torch.sigmoid(b_raw.transpose(1, 2))

        if self.use_kernels:
            o = gated_delta_net_training(q, k, v, g, beta) if training else fused_chunked_gated_delta_net_inference(q, k, v, g, beta)
        else:
            o = ref_gdn(q, k, v, g, beta)

        x = x + self.o_proj(o.transpose(1, 2).reshape(B, L, -1))
        x = x + self.mlp(x)
        return x


class SparseAttnLayer(nn.Module):
    def __init__(self, hidden: int, n_heads: int, head_dim: int, inter: int, use_kernels: bool):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.use_kernels = use_kernels
        self.qkv = nn.Linear(hidden, 3 * n_heads * head_dim, bias=False)
        self.q_norm = nn.Parameter(torch.ones(head_dim))
        self.k_norm = nn.Parameter(torch.ones(head_dim))
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False)
        self.mlp = SwiGLUMLP(hidden, inter)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, block_idx: torch.Tensor, training: bool = False) -> torch.Tensor:
        B, L, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim)
        k = k.view(B, L, self.n_heads, self.head_dim)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        if self.use_kernels:
            q, k = (
                fused_qk_norm_rope_training(q, k, self.q_norm, self.k_norm, cos, sin)
                if training
                else fused_qk_norm_rope_inference(q, k, self.q_norm, self.k_norm, cos, sin)
            )
            q, k = q.transpose(1, 2), k.transpose(1, 2)
            o = (
                fused_block_sparse_attention_training(q, k, v, block_idx, block_size=64)
                if training
                else fused_block_sparse_attention_inference(q, k, v, block_idx, block_size=64)
            )
        else:
            q, k = ref_qkr(q, k, self.q_norm, self.k_norm, cos, sin)
            q, k = q.transpose(1, 2), k.transpose(1, 2)
            o = ref_bsa(q, k, v, block_idx, block_size=64)

        x = x + self.o_proj(o.transpose(1, 2).reshape(B, L, -1))
        x = x + self.mlp(x)
        return x


class Qwen4HybridStack(nn.Module):
    """8-layer Qwen4-style 3:1 hybrid stack (6 Gated DeltaNet + 2 QSA layers)."""

    def __init__(self, hidden: int = 1024, n_heads: int = 16, head_dim: int = 64, inter: int = 3072, use_kernels: bool = False):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(8):
            if (i + 1) % 4 == 0:
                self.layers.append(SparseAttnLayer(hidden, n_heads, head_dim, inter, use_kernels))
            else:
                self.layers.append(DeltaNetLayer(hidden, n_heads, head_dim, inter, use_kernels))

    def forward(self, x, cos, sin, block_idx, training: bool = False):
        for layer in self.layers:
            if isinstance(layer, SparseAttnLayer):
                x = layer(x, cos, sin, block_idx, training=training)
            else:
                x = layer(x, training=training)
        return x


def _time_cuda(fn, warmup: int = 3, iters: int = 8) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main() -> int:
    device = "cuda"
    dtype = torch.bfloat16
    B, L, H, D = 2, 1024, 16, 64
    hidden = H * D

    x = torch.randn((B, L, hidden), device=device, dtype=dtype)
    angles = torch.randn((L, D // 2), device=device, dtype=torch.float32)
    cos, sin = angles.cos(), angles.sin()
    block_idx = make_causal_block_indices(B, H, L, block_size=64, k_blocks=4, device=device)

    eager_model = Qwen4HybridStack(hidden=hidden, n_heads=H, head_dim=D, inter=3072, use_kernels=False).to(device=device, dtype=dtype)
    fast_model = Qwen4HybridStack(hidden=hidden, n_heads=H, head_dim=D, inter=3072, use_kernels=True).to(device=device, dtype=dtype)

    # 1. End-to-end Prefill Inference (L=1024)
    with torch.no_grad():
        eager_prefill_ms = _time_cuda(lambda: eager_model(x, cos, sin, block_idx, training=False), warmup=1, iters=3)
        fast_prefill_ms = _time_cuda(lambda: fast_model(x, cos, sin, block_idx, training=False), warmup=3, iters=10)

    # 2. End-to-end Training Step (L=512, fwd + bwd)
    L_tr = 512
    x_tr = torch.randn((B, L_tr, hidden), device=device, dtype=dtype, requires_grad=True)
    cos_tr, sin_tr = cos[:L_tr], sin[:L_tr]
    bidx_tr = make_causal_block_indices(B, H, L_tr, block_size=64, k_blocks=4, device=device)
    dy = torch.randn_like(x_tr)

    def _step(model):
        model.zero_grad(set_to_none=True)
        x_tr.grad = None
        (model(x_tr, cos_tr, sin_tr, bidx_tr, training=True) * dy).sum().backward()

    eager_train_ms = _time_cuda(lambda: _step(eager_model), warmup=1, iters=2)
    fast_train_ms = _time_cuda(lambda: _step(fast_model), warmup=2, iters=5)

    out = {
        "model": "Qwen4-style 8-layer 3:1 Hybrid Stack (6 DeltaNet + 2 QSA + real cuBLAS MLPs)",
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "bfloat16",
        "prefill_L1024": {
            "eager_ms": round(eager_prefill_ms, 2),
            "kernelized_ms": round(fast_prefill_ms, 2),
            "e2e_speedup": round(eager_prefill_ms / fast_prefill_ms, 2),
        },
        "training_L512_fwd_bwd": {
            "eager_ms": round(eager_train_ms, 2),
            "kernelized_ms": round(fast_train_ms, 2),
            "e2e_speedup": round(eager_train_ms / fast_train_ms, 2),
        },
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
