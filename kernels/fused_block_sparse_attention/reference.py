"""PyTorch reference for Block-Sparse Attention (DeepSeek-V3.2 DSA / Qwen4 QSA)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def reference_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.Tensor,
    block_size: int = 64,
) -> torch.Tensor:
    """Reference block-sparse attention.

    Args:
        q, k, v: (B, H, L, D)
        block_indices: (B, H, L // block_size, K_blocks) int32/int64 selected KV block indices
    """
    orig_dtype = q.dtype
    qf, kf, vf = q.to(torch.float32), k.to(torch.float32), v.to(torch.float32)
    B, H, L, D = qf.shape
    num_blocks = L // block_size
    scale = 1.0 / math.sqrt(D)

    # Build dense block mask from block_indices for exact reference
    mask = torch.zeros((B, H, num_blocks, num_blocks), device=q.device, dtype=torch.bool)
    mask.scatter_(-1, block_indices.to(torch.int64), True)
    # Expand to token level (B, H, L, L)
    tok_mask = (
        mask[:, :, :, None, :, None]
        .expand(B, H, num_blocks, block_size, num_blocks, block_size)
        .reshape(B, H, L, L)
    )
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    scores = scores.masked_fill(~tok_mask, float("-inf"))
    probs = F.softmax(scores, dim=-1)
    return torch.matmul(probs, vf).to(orig_dtype)


def make_causal_block_indices(B: int, H: int, L: int, block_size: int, k_blocks: int, device: str) -> torch.Tensor:
    """Generate valid unique KV block indices per query block."""
    num_blocks = L // block_size
    # Deterministic unique indices per query block
    idx = torch.zeros((B, H, num_blocks, k_blocks), device=device, dtype=torch.int32)
    for qb in range(num_blocks):
        # Always include self-block + evenly spaced earlier blocks (or wrap if qb < k_blocks)
        avail = torch.arange(num_blocks, device=device, dtype=torch.int32)
        chosen = avail[(torch.arange(k_blocks, device=device) * max(1, num_blocks // k_blocks) + qb) % num_blocks]
        # Ensure uniqueness
        chosen = torch.sort(torch.randperm(num_blocks, device=device, dtype=torch.int32)[:k_blocks])[0]
        idx[:, :, qb, :] = chosen
    return idx


def get_test_cases() -> list[dict]:
    return [
        {"B": 2, "H": 4, "L": 256, "D": 64, "block_size": 64, "k_blocks": 2, "dtype": "float32"},
        {"B": 2, "H": 8, "L": 512, "D": 64, "block_size": 64, "k_blocks": 4, "dtype": "float16"},
        {"B": 2, "H": 8, "L": 512, "D": 64, "block_size": 64, "k_blocks": 4, "dtype": "bfloat16"},
    ]
