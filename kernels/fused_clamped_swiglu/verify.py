"""Standalone 3-mode verification for fused_clamped_swiglu."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_clamped_swiglu import (
    fused_clamped_swiglu_compile,
    fused_clamped_swiglu_inference,
    fused_clamped_swiglu_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_clamped_swiglu_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_clamped_swiglu_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        shape = tc["shape"]
        atol = 3e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-5)
        rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)

        gate = torch.randn(shape, device=device, dtype=dtype) * 4.0
        up = torch.randn(shape, device=device, dtype=dtype) * 4.0
        # Avoid exact clamp kink points (+/-7.0) where subgradient is non-unique
        gate = torch.where(gate == 7.0, gate + 0.1, gate)
        up = torch.where(up.abs() == 7.0, up + 0.1, up)

        ref_y = reference_forward(gate, up)
        inf_y = fused_clamped_swiglu_inference(gate, up)
        inf_pass = bool(torch.allclose(inf_y, ref_y, atol=atol, rtol=rtol))

        g_r, u_r = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
        dy = torch.randn_like(gate)
        reference_forward(g_r, u_r).backward(dy)

        g_t, u_t = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
        fused_clamped_swiglu_training(g_t, u_t).backward(dy)

        bwd_atol = 1e-1 if dtype == torch.bfloat16 else (5e-2 if dtype == torch.float16 else 1e-4)
        bwd_rtol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-3
        dg_pass = bool(torch.allclose(g_t.grad, g_r.grad, atol=bwd_atol, rtol=bwd_rtol))
        du_pass = bool(torch.allclose(u_t.grad, u_r.grad, atol=bwd_atol, rtol=bwd_rtol))
        tr_pass = dg_pass and du_pass

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            comp_y = compiled_fn(gate, up)
            comp_mode = "fullgraph"
        else:
            comp_y = fused_clamped_swiglu_compile(gate, up)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(comp_y, ref_y, atol=atol, rtol=rtol))

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        case_out = {"shape": list(shape), "dtype": tc["dtype"], "inference_passed": inf_pass, "training_passed": tr_pass, "compile_passed": comp_pass, "compile_mode": comp_mode, "passed": passed}
        if not tr_pass:
            case_out["max_err_dg"] = float((g_t.grad - g_r.grad).abs().max().item())
            case_out["max_err_du"] = float((u_t.grad - u_r.grad).abs().max().item())
        results.append(case_out)

    print(json.dumps({"op": "fused_clamped_swiglu", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
