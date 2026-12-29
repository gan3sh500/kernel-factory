"""Standalone 3-mode verification for fused_ergo_gated_residual."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_ergo_gated_residual import (
    fused_ergo_gated_residual_compile,
    fused_ergo_gated_residual_inference,
    fused_ergo_gated_residual_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_ergo_gated_residual_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_ergo_gated_residual_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        rows, D = tc["rows"], tc["D"]
        atol = 3e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)
        rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)

        x = torch.randn((rows, D), device=device, dtype=dtype)
        res = torch.randn((rows, D), device=device, dtype=torch.float32)
        w = torch.randn((D,), device=device, dtype=dtype) * 0.5 + 1.0
        g = torch.randn((D,), device=device, dtype=dtype) * 0.5

        ref_y = reference_forward(x, res, w, g)
        inf_y = fused_ergo_gated_residual_inference(x, res, w, g)
        inf_pass = bool(torch.allclose(inf_y, ref_y, atol=atol, rtol=rtol))

        x_r, r_r, w_r, g_r = (
            x.clone().requires_grad_(True),
            res.clone().requires_grad_(True),
            w.clone().requires_grad_(True),
            g.clone().requires_grad_(True),
        )
        dy = torch.randn_like(ref_y) * 0.2
        reference_forward(x_r, r_r, w_r, g_r).backward(dy)

        x_t, r_t, w_t, g_t = (
            x.clone().requires_grad_(True),
            res.clone().requires_grad_(True),
            w.clone().requires_grad_(True),
            g.clone().requires_grad_(True),
        )
        fused_ergo_gated_residual_training(x_t, r_t, w_t, g_t).backward(dy)

        bwd_atol = 1e-1 if dtype == torch.bfloat16 else (5e-2 if dtype == torch.float16 else 1e-3)
        bwd_rtol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-3
        tr_pass = all(
            bool(torch.allclose(a, b, atol=bwd_atol * mult, rtol=bwd_rtol))
            for a, b, mult in [
                (x_t.grad, x_r.grad, 1),
                (r_t.grad, r_r.grad, 1),
                (w_t.grad, w_r.grad, 2),
                (g_t.grad, g_r.grad, 2),
            ]
        )

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            comp_y = compiled_fn(x, res, w, g)
            comp_mode = "fullgraph"
        else:
            comp_y = fused_ergo_gated_residual_compile(x, res, w, g)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(comp_y, ref_y, atol=atol, rtol=rtol))

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append(
            {
                "rows": rows,
                "D": D,
                "dtype": tc["dtype"],
                "inference_passed": inf_pass,
                "training_passed": tr_pass,
                "compile_passed": comp_pass,
                "compile_mode": comp_mode,
                "passed": passed,
            }
        )

    print(json.dumps({"op": "fused_ergo_gated_residual", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
