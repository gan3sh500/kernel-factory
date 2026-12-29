"""Standalone 3-mode verification for fused_snake_activation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_snake_activation import (
    fused_snake_activation_compile,
    fused_snake_activation_inference,
    fused_snake_activation_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_snake_activation_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_snake_activation_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        B, C, T = tc["B"], tc["C"], tc["T"]
        atol = 3e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-5)
        rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)

        x = torch.randn((B, C, T), device=device, dtype=dtype)
        alpha = torch.rand((C,), device=device, dtype=dtype) * 1.5 + 0.5
        beta = torch.rand((C,), device=device, dtype=dtype) * 1.5 + 0.5

        ref_y = reference_forward(x, alpha, beta)
        inf_y = fused_snake_activation_inference(x, alpha, beta)
        inf_pass = bool(torch.allclose(inf_y, ref_y, atol=atol, rtol=rtol))

        x_r, a_r, b_r = x.clone().requires_grad_(True), alpha.clone().requires_grad_(True), beta.clone().requires_grad_(True)
        dy = torch.randn_like(x)
        reference_forward(x_r, a_r, b_r).backward(dy)

        x_t, a_t, b_t = x.clone().requires_grad_(True), alpha.clone().requires_grad_(True), beta.clone().requires_grad_(True)
        fused_snake_activation_training(x_t, a_t, b_t).backward(dy)

        bwd_atol = 1e-1 if dtype == torch.bfloat16 else (5e-2 if dtype == torch.float16 else 1e-3)
        bwd_rtol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-3
        tr_pass = (
            bool(torch.allclose(x_t.grad, x_r.grad, atol=bwd_atol, rtol=bwd_rtol))
            and bool(torch.allclose(a_t.grad, a_r.grad, atol=bwd_atol * 2, rtol=bwd_rtol))
            and bool(torch.allclose(b_t.grad, b_r.grad, atol=bwd_atol * 2, rtol=bwd_rtol))
        )

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            comp_y = compiled_fn(x, alpha, beta)
            comp_mode = "fullgraph"
        else:
            comp_y = fused_snake_activation_compile(x, alpha, beta)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(comp_y, ref_y, atol=atol, rtol=rtol))

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append(
            {
                "B": B,
                "C": C,
                "T": T,
                "dtype": tc["dtype"],
                "inference_passed": inf_pass,
                "training_passed": tr_pass,
                "compile_passed": comp_pass,
                "compile_mode": comp_mode,
                "passed": passed,
            }
        )

    print(json.dumps({"op": "fused_snake_activation", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
