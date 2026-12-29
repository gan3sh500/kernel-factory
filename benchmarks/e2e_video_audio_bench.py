"""End-to-End Benchmarks: (1) Wan2.1/LTX-2.5 3D Video DiT Stack & (2) BigVGAN/DAC Audio Vocoder Stack on L4."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
for k in ["fused_3d_window_attention", "fused_snake_activation"]:
    sys.path.insert(0, str(ROOT / "kernels" / k / "torch-ext"))

from fused_3d_window_attention import fused_3d_window_attention_inference
from fused_snake_activation import fused_snake_activation_inference

# Import eager 3D window attention reference cleanly
sys.path.insert(0, str(ROOT / "kernels" / "fused_3d_window_attention"))
from reference import reference_forward as ref_3d_win_attn


class VideoDiTBlock(nn.Module):
    def __init__(self, d_model: int = 1024, n_heads: int = 16, use_kernels: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_kernels = use_kernels
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, 4 * d_model, bias=False)
        self.fc2 = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, H, W, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, H, W, 3, self.n_heads, self.d_head).permute(4, 0, 5, 1, 2, 3, 6)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.use_kernels:
            attn = fused_3d_window_attention_inference(q, k, v, 4, 4, 4)
        else:
            attn = ref_3d_win_attn(q, k, v, 4, 4, 4)
        attn = attn.permute(0, 2, 3, 4, 1, 5).reshape(B, T, H, W, D)
        x = x + self.proj(attn)
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class BigVGANResBlock(nn.Module):
    def __init__(self, channels: int = 256, use_kernels: bool = False):
        super().__init__()
        self.use_kernels = use_kernels
        self.a1 = nn.Parameter(torch.ones(channels))
        self.b1 = nn.Parameter(torch.ones(channels))
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.a2 = nn.Parameter(torch.ones(channels))
        self.b2 = nn.Parameter(torch.ones(channels))
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)

    def _snake(self, x, a, b):
        if self.use_kernels:
            return fused_snake_activation_inference(x, a, b)
        xf = x.float()
        s = torch.sin(a.float().view(1, -1, 1) * xf)
        return (xf + (s * s) / (b.float().view(1, -1, 1) + 1e-9)).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self._snake(x, self.a1, self.b1))
        h = self.conv2(self._snake(h, self.a2, self.b2))
        return x + h


def time_cold(fn, warmup: int = 5, iters: int = 15) -> float:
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

    # 1. Wan2.1 / LTX-2.5 8-Layer 3D Video DiT Stack
    dit_eager = nn.Sequential(*[VideoDiTBlock(1024, 16, use_kernels=False) for _ in range(8)]).to(device=device, dtype=dtype).eval()
    dit_kern = nn.Sequential(*[VideoDiTBlock(1024, 16, use_kernels=True) for _ in range(8)]).to(device=device, dtype=dtype).eval()
    x_vid = torch.randn((1, 16, 32, 32, 1024), device=device, dtype=dtype)
    with torch.no_grad():
        dit_e_ms = time_cold(lambda: dit_eager(x_vid))
        dit_k_ms = time_cold(lambda: dit_kern(x_vid))

    # 2. BigVGAN / DAC 6-Block Audio Vocoder Stack
    voc_eager = nn.Sequential(*[BigVGANResBlock(256, use_kernels=False) for _ in range(6)]).to(device=device, dtype=dtype).eval()
    voc_kern = nn.Sequential(*[BigVGANResBlock(256, use_kernels=True) for _ in range(6)]).to(device=device, dtype=dtype).eval()
    x_aud = torch.randn((1, 256, 65536), device=device, dtype=dtype)
    with torch.no_grad():
        voc_e_ms = time_cold(lambda: voc_eager(x_aud))
        voc_k_ms = time_cold(lambda: voc_kern(x_aud))

    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(0),
                "dtype": "bfloat16",
                "wan21_ltx25_8layer_3d_dit": {
                    "eager_ms": round(dit_e_ms, 2),
                    "kernelized_ms": round(dit_k_ms, 2),
                    "e2e_speedup": round(dit_e_ms / dit_k_ms, 2),
                },
                "bigvgan_dac_6block_vocoder": {
                    "eager_ms": round(voc_e_ms, 2),
                    "kernelized_ms": round(voc_k_ms, 2),
                    "e2e_speedup": round(voc_e_ms / voc_k_ms, 2),
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
