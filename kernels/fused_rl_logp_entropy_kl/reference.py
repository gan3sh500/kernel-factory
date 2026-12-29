"""PyTorch reference for Fused RL Log-Prob + Entropy + Schulman KL (PPO / GRPO / verl / TRL)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def reference_forward(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ref_logp: torch.Tensor,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Reference per-token RL stats over [N, V] logits:
      - logp[i]    = log_softmax(logits[i] / T)[targets[i]]
      - entropy[i] = -sum_v p[i, v] * log p[i, v]
      - kl[i]      = exp(ref_logp[i] - logp[i]) - (ref_logp[i] - logp[i]) - 1  (Schulman k3 estimator)
    """
    scaled = logits.float() / temperature
    log_probs = F.log_softmax(scaled, dim=-1)
    probs = log_probs.exp()
    logp = log_probs.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1)
    entropy = -(probs * log_probs).sum(dim=-1)
    diff = ref_logp.float() - logp
    kl = torch.exp(diff.clamp(-20.0, 20.0)) - diff - 1.0
    return logp, entropy, kl


def get_test_cases() -> list[dict]:
    return [
        {"N": 64, "V": 4096, "dtype": "float32"},
        {"N": 128, "V": 32768, "dtype": "float16"},
        {"N": 128, "V": 32768, "dtype": "bfloat16"},
        {"N": 128, "V": 128256, "dtype": "bfloat16"},
    ]
