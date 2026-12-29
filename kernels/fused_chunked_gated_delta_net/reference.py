"""PyTorch reference for Chunked Gated DeltaNet (Qwen3.5 / Qwen4 long-context prefill)."""

from __future__ import annotations

import torch


def reference_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Exact recurrent reference for Gated DeltaNet."""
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


def get_test_cases() -> list[dict]:
    return [
        {"B": 2, "H": 4, "L": 128, "D": 64, "dtype": "float32"},
        {"B": 2, "H": 8, "L": 256, "D": 64, "dtype": "float16"},
        {"B": 2, "H": 8, "L": 256, "D": 64, "dtype": "bfloat16"},
    ]
