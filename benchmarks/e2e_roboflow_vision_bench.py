"""End-to-end Roboflow Vision Encoder benchmark (12-block SAM 2 / Florence-2 2D Window ViT)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kernels" / "fused_window_attention_2d" / "torch-ext"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from fused_window_attention_2d import fused_window_attention_2d_inference, fused_window_attention_2d_training

spec = importlib.util.spec_from_file_location("win2d_ref", ROOT / "kernels" / "fused_window_attention_2d" / "reference.py")
win2d_ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(win2d_ref)


class WindowViTBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, use_kernel: bool):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.use_kernel = use_kernel
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, 4 * dim, bias=False)
        self.fc2 = nn.Linear(4 * dim, dim, bias=False)

    def forward(self, x: torch.Tensor, training: bool = False) -> torch.Tensor:
        B, H, W, C = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(B, H, W, 3, self.n_heads, self.head_dim).unbind(dim=3)
        if self.use_kernel:
            o = fused_window_attention_2d_training(q, k, v, 8) if training else fused_window_attention_2d_inference(q, k, v, 8)
        else:
            o = win2d_ref.reference_forward(q, k, v, 8)
        x = x + self.proj(o.reshape(B, H, W, C))
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


def _time_cuda(fn, warmup: int = 5, iters: int = 20) -> float:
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
    device, dtype = "cuda", torch.bfloat16
    B, H, W, C, n_heads = 2, 64, 64, 768, 12  # 1024x1024 image @ patch 16 -> 64x64 feature map
    x = torch.randn((B, H, W, C), device=device, dtype=dtype)

    eager = nn.ModuleList([WindowViTBlock(C, n_heads, False) for _ in range(12)]).to(device=device, dtype=dtype)
    fast = nn.ModuleList([WindowViTBlock(C, n_heads, True) for _ in range(12)]).to(device=device, dtype=dtype)

    def _run(blocks, inp, tr=False):
        out = inp
        for blk in blocks:
            out = blk(out, training=tr)
        return out

    with torch.no_grad():
        eager_inf = _time_cuda(lambda: _run(eager, x, False))
        fast_inf = _time_cuda(lambda: _run(fast, x, False))

    x_tr = x.clone().requires_grad_(True)
    dy = torch.randn_like(x)

    def _step(blocks):
        for blk in blocks:
            blk.zero_grad(set_to_none=True)
        x_tr.grad = None
        (_run(blocks, x_tr, True) * dy).sum().backward()

    eager_tr = _time_cuda(lambda: _step(eager), warmup=3, iters=10)
    fast_tr = _time_cuda(lambda: _step(fast), warmup=3, iters=10)

    print(json.dumps({
        "model": "12-block SAM 2 / Florence-2 2D Window ViT Encoder (64x64, dim=768, real cuBLAS MLPs)",
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "bfloat16",
        "inference": {"eager_ms": round(eager_inf, 2), "kernelized_ms": round(fast_inf, 2), "e2e_speedup": round(eager_inf / fast_inf, 2)},
        "training_fwd_bwd": {"eager_ms": round(eager_tr, 2), "kernelized_ms": round(fast_tr, 2), "e2e_speedup": round(eager_tr / fast_tr, 2)},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
