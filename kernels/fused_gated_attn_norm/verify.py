"""Standalone 3-mode verification for fused_gated_attn_norm."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_gated_attn_norm import (
    fused_gated_attn_norm_compile,
    fused_gated_attn_norm_inference,
    fused_gated_attn_norm_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_gated_attn_norm_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_gated_attn_norm_compile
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

        o = torch.randn(shape, device=device, dtype=dtype)
        gate = torch.randn(shape, device=device, dtype=dtype)
        w = torch.randn((shape[-1],), device=device, dtype=dtype)

        ref_y = reference_forward(o, gate, w)
        inf_y = fused_gated_attn_norm_inference(o, gate, w)
        inf_pass = bool(torch.allclose(inf_y, ref_y, atol=atol, rtol=rtol))

        o_r, g_r, w_r = o.clone().requires_grad_(True), gate.clone().requires_grad_(True), w.clone().requires_grad_(True)
        dy = torch.randn_like(o)
        reference_forward(o_r, g_r, w_r).backward(dy)

        o_t, g_t, w_t = o.clone().requires_grad_(True), gate.clone().requires_grad_(True), w.clone().requires_grad_(True)
        fused_gated_attn_norm_training(o_t, g_t, w_t).backward(dy)

        bwd_atol = 1e-1 if dtype == torch.bfloat16 else (5e-2 if dtype == torch.float16 else 1e-4)
        bwd_rtol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-3
        w_atol = 1.0 if dtype == torch.bfloat16 else bwd_atol
        tr_pass = (
            bool(torch.allclose(o_t.grad, o_r.grad, atol=bwd_atol, rtol=bwd_rtol))
            and bool(torch.allclose(g_t.grad, g_r.grad, atol=bwd_atol, rtol=bwd_rtol))
            and bool(torch.allclose(w_t.grad, w_r.grad, atol=w_atol, rtol=bwd_rtol))
        )

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            comp_y = compiled_fn(o, gate, w)
            comp_mode = "fullgraph"
        else:
            comp_y = fused_gated_attn_norm_compile(o, gate, w)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(comp_y, ref_y, atol=atol, rtol=rtol))

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append(
            {
                "shape": list(shape),
                "dtype": tc["dtype"],
                "inference_passed": inf_pass,
                "training_passed": tr_pass,
                "compile_passed": comp_pass,
                "compile_mode": comp_mode,
                "passed": passed,
            }
        )

    print(json.dumps({"op": "fused_gated_attn_norm", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
