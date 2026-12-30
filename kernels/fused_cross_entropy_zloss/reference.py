"""PyTorch reference for Fused Cross-Entropy + Logit Z-Loss (OLMo-2 / Gemma / Chameleon / TRL)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def reference_forward(
    logits: torch.Tensor,
    targets: torch.Tensor,
    z_loss_weight: float = 1e-4,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Reference Cross-Entropy + Z-Loss: mean over valid tokens of (CE(logits, targets) + z_w * logsumexp(logits)^2)."""
    lf = logits.float()
    valid = targets != ignore_index
    ce = F.cross_entropy(lf, targets.long(), ignore_index=ignore_index, reduction="none")
    lse = torch.logsumexp(lf, dim=-1)
    z_loss = z_loss_weight * (lse * lse) * valid.float()
    denom = valid.float().sum().clamp(min=1.0)
    return (ce + z_loss).sum() / denom


def get_test_cases() -> list[dict]:
    return [
        {"N": 64, "V": 4096, "dtype": "float32"},
        {"N": 128, "V": 32768, "dtype": "float16"},
        {"N": 128, "V": 32768, "dtype": "bfloat16"},
        {"N": 128, "V": 128256, "dtype": "bfloat16"},
    ]
