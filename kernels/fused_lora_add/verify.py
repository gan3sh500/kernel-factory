"""Standalone 3-mode verification for fused_lora_add."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_lora_add import (
    fused_lora_add_compile,
    fused_lora_add_inference,
    fused_lora_add_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_lora_add_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_lora_add_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        M, N, R = tc["M"], tc["N"], tc["R"]
        atol = 3e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 2e-3)
        rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 2e-3)

        base_out = torch.randn((M, N), device=device, dtype=dtype) * 0.2
        h = torch.randn((M, R), device=device, dtype=dtype) * 0.2
        lora_B = torch.randn((N, R), device=device, dtype=dtype) * 0.1

        ref_y = reference_forward(base_out, h, lora_B)
        inf_y = fused_lora_add_inference(base_out, h, lora_B)
        inf_pass = bool(torch.allclose(inf_y, ref_y, atol=atol, rtol=rtol))

        bo_r, h_r, b_r = base_out.clone().requires_grad_(True), h.clone().requires_grad_(True), lora_B.clone().requires_grad_(True)
        dy = torch.randn_like(ref_y) * 0.1
        reference_forward(bo_r, h_r, b_r).backward(dy)

        bo_t, h_t, b_t = base_out.clone().requires_grad_(True), h.clone().requires_grad_(True), lora_B.clone().requires_grad_(True)
        fused_lora_add_training(bo_t, h_t, b_t).backward(dy)

        bwd_atol = 1e-1 if dtype == torch.bfloat16 else (5e-2 if dtype == torch.float16 else 5e-3)
        bwd_rtol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 5e-3
        tr_pass = all(
            bool(torch.allclose(a, b, atol=bwd_atol, rtol=bwd_rtol))
            for a, b in [(bo_t.grad, bo_r.grad), (h_t.grad, h_r.grad), (b_t.grad, b_r.grad)]
        )

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            comp_y = compiled_fn(base_out, h, lora_B)
            comp_mode = "fullgraph"
        else:
            comp_y = fused_lora_add_compile(base_out, h, lora_B)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(comp_y, ref_y, atol=atol, rtol=rtol))

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append(
            {
                "M": M,
                "N": N,
                "R": R,
                "dtype": tc["dtype"],
                "inference_passed": inf_pass,
                "training_passed": tr_pass,
                "compile_passed": comp_pass,
                "compile_mode": comp_mode,
                "passed": passed,
            }
        )

    print(json.dumps({"op": "fused_lora_add", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
