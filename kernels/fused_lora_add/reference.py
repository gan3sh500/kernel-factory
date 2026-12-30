"""PyTorch reference for Fused LoRA Residual Add (PEFT / TRL / Diffusers LoRA)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def reference_forward(
    base_out: torch.Tensor,
    h: torch.Tensor,
    lora_B: torch.Tensor,
    scaling: float = 2.0,
) -> torch.Tensor:
    """Reference LoRA output merge: base_out + scaling * (h @ lora_B.T)."""
    orig_dtype = base_out.dtype
    out = base_out.float() + scaling * F.linear(h.float(), lora_B.float())
    return out.to(orig_dtype)


def get_test_cases() -> list[dict]:
    return [
        {"M": 256, "N": 1024, "R": 16, "dtype": "float32"},
        {"M": 1024, "N": 4096, "R": 32, "dtype": "float16"},
        {"M": 1024, "N": 4096, "R": 32, "dtype": "bfloat16"},
        {"M": 2048, "N": 4096, "R": 64, "dtype": "bfloat16"},
    ]
