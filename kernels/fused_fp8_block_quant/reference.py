"""PyTorch reference for Fused FP8 Block-Wise Dynamic Quantization (DeepSeek-V3 / Qwen3 / Llama-4)."""

from __future__ import annotations

import torch

FP8_MAX = 448.0


def reference_forward(
    x: torch.Tensor,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference 128-element block-wise dynamic FP8 E4M3 quantization -> (x_fp8, scales)."""
    orig_shape = x.shape
    K = orig_shape[-1]
    assert K % block_size == 0
    xf = x.float().view(*orig_shape[:-1], K // block_size, block_size)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scales = (amax / FP8_MAX).squeeze(-1)
    q = (xf / (amax / FP8_MAX)).clamp(-FP8_MAX, FP8_MAX).view(orig_shape)
    return q.to(torch.float8_e4m3fn), scales


def get_test_cases() -> list[dict]:
    return [
        {"rows": 256, "K": 1024, "block_size": 128, "dtype": "float32"},
        {"rows": 2048, "K": 4096, "block_size": 128, "dtype": "float16"},
        {"rows": 2048, "K": 4096, "block_size": 128, "dtype": "bfloat16"},
        {"rows": 4096, "K": 7168, "block_size": 128, "dtype": "bfloat16"},
    ]
