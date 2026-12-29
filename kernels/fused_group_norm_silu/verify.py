"""Standalone 3-mode verification for fused_group_norm_silu."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_group_norm_silu import (
    fused_group_norm_silu_compile,
    fused_group_norm_silu_inference,
    fused_group_norm_silu_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_group_norm_silu_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_group_norm_silu_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        B, C, H, W, G = tc["B"], tc["C"], tc["H"], tc["W"], tc["num_groups"]
        atol = 3e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-5)
        rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)

        x = torch.randn((B, C, H, W), device=device, dtype=dtype)
        w = torch.randn((C,), device=device, dtype=dtype)
        b = torch.randn((C,), device=device, dtype=dtype) * 0.2

        ref_y = reference_forward(x, w, b, num_groups=G)
        inf_y = fused_group_norm_silu_inference(x, w, b, num_groups=G)
        inf_pass = bool(torch.allclose(inf_y, ref_y, atol=atol, rtol=rtol))

        x_r, w_r, b_r = x.clone().requires_grad_(True), w.clone().requires_grad_(True), b.clone().requires_grad_(True)
        dy = torch.randn_like(x)
        reference_forward(x_r, w_r, b_r, num_groups=G).backward(dy)

        x_t, w_t, b_t = x.clone().requires_grad_(True), w.clone().requires_grad_(True), b.clone().requires_grad_(True)
        fused_group_norm_silu_training(x_t, w_t, b_t, num_groups=G).backward(dy)

        bwd_atol = 1e-1 if dtype == torch.bfloat16 else (5e-2 if dtype == torch.float16 else 1e-4)
        bwd_rtol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-3
        wb_atol = 1.0 if dtype == torch.bfloat16 else bwd_atol
        tr_pass = (
            bool(torch.allclose(x_t.grad, x_r.grad, atol=bwd_atol, rtol=bwd_rtol))
            and bool(torch.allclose(w_t.grad, w_r.grad, atol=wb_atol, rtol=bwd_rtol))
            and bool(torch.allclose(b_t.grad, b_r.grad, atol=wb_atol, rtol=bwd_rtol))
        )

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            comp_y = compiled_fn(x, w, b, num_groups=G)
            comp_mode = "fullgraph"
        else:
            comp_y = fused_group_norm_silu_compile(x, w, b, num_groups=G)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(comp_y, ref_y, atol=atol, rtol=rtol))

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append({**tc, "inference_passed": inf_pass, "training_passed": tr_pass, "compile_passed": comp_pass, "compile_mode": comp_mode, "passed": passed})

    print(json.dumps({"op": "fused_group_norm_silu", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
