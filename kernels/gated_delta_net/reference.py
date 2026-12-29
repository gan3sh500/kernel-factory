"""PyTorch reference for Gated DeltaNet recurrent linear attention (Qwen3-Next / Kimi / DeltaNet)."""

from __future__ import annotations

import torch


def reference_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Reference recurrent Gated DeltaNet.

    Args:
        q, k, v: (B, H, L, D)
        g: (B, H, L) log-decay gate (alpha = exp(g) <= 1)
        beta: (B, H, L) write strength in (0, 1)
    """
    orig_dtype = q.dtype
    qf, kf, vf = q.to(torch.float32), k.to(torch.float32), v.to(torch.float32)
    gf, bf = g.to(torch.float32), beta.to(torch.float32)

    B, H, L, D = qf.shape
    S = torch.zeros((B, H, D, D), device=q.device, dtype=torch.float32)
    outputs = []
    for t in range(L):
        alpha_t = torch.exp(gf[:, :, t])[:, :, None, None]
        beta_t = bf[:, :, t][:, :, None]
        k_t = kf[:, :, t, :]
        v_t = vf[:, :, t, :]
        q_t = qf[:, :, t, :]

        S = alpha_t * S
        v_hat = torch.einsum("bhij,bhi->bhj", S, k_t)
        delta = beta_t * (v_t - v_hat)
        S = S + torch.einsum("bhi,bhj->bhij", k_t, delta)
        o_t = torch.einsum("bhij,bhi->bhj", S, q_t)
        outputs.append(o_t)

    return torch.stack(outputs, dim=2).to(orig_dtype)


def get_test_cases() -> list[dict]:
    return [
        {"B": 2, "H": 4, "L": 64, "D": 64, "dtype": "float32"},
        {"B": 2, "H": 8, "L": 128, "D": 64, "dtype": "float16"},
        {"B": 2, "H": 8, "L": 128, "D": 64, "dtype": "bfloat16"},
        {"B": 1, "H": 8, "L": 1, "D": 64, "dtype": "bfloat16"},
    ]
