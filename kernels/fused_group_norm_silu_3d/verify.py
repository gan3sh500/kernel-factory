"""Standalone 3-mode verification for fused_group_norm_silu_3d."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_group_norm_silu_3d import (
    fused_group_norm_silu_3d_compile,
    fused_group_norm_silu_3d_inference,
    fused_group_norm_silu_3d_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_group_norm_silu_3d_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_group_norm_silu_3d_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        B, C, T, H, W, G = tc["B"], tc["C"], tc["T"], tc["H"], tc["W"], tc["num_groups"]
        atol = 3e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)
        rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)

        x = torch.randn((B, C, T, H, W), device=device, dtype=dtype)
        w = torch.randn((C,), device=device, dtype=dtype) * 0.5 + 1.0
        b = torch.randn((C,), device=device, dtype=dtype) * 0.1

        ref_y = reference_forward(x, w, b, G)
        inf_y = fused_group_norm_silu_3d_inference(x, w, b, G)
        inf_pass = bool(torch.allclose(inf_y, ref_y, atol=atol, rtol=rtol))

        x_r, w_r, b_r = x.clone().requires_grad_(True), w.clone().requires_grad_(True), b.clone().requires_grad_(True)
        dy = torch.randn_like(x)
        reference_forward(x_r, w_r, b_r, G).backward(dy)

        x_t, w_t, b_t = x.clone().requires_grad_(True), w.clone().requires_grad_(True), b.clone().requires_grad_(True)
        fused_group_norm_silu_3d_training(x_t, w_t, b_t, G).backward(dy)

        bwd_atol = 1e-1 if dtype == torch.bfloat16 else (5e-2 if dtype == torch.float16 else 1e-3)
        bwd_rtol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-3
        tr_pass = (
            bool(torch.allclose(x_t.grad, x_r.grad, atol=bwd_atol, rtol=bwd_rtol))
            and bool(torch.allclose(w_t.grad, w_r.grad, atol=bwd_atol * 4, rtol=bwd_rtol))
            and bool(torch.allclose(b_t.grad, b_r.grad, atol=bwd_atol * 4, rtol=bwd_rtol))
        )

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            comp_y = compiled_fn(x, w, b, G)
            comp_mode = "fullgraph"
        else:
            comp_y = fused_group_norm_silu_3d_compile(x, w, b, G)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(comp_y, ref_y, atol=atol, rtol=rtol))

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append(
            {
                "B": B,
                "C": C,
                "T": T,
                "H": H,
                "W": W,
                "num_groups": G,
                "dtype": tc["dtype"],
                "inference_passed": inf_pass,
                "training_passed": tr_pass,
                "compile_passed": comp_pass,
                "compile_mode": comp_mode,
                "passed": passed,
            }
        )

    print(json.dumps({"op": "fused_group_norm_silu_3d", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
