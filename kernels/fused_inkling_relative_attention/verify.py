"""Standalone 3-mode verification for fused_inkling_relative_attention."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_inkling_relative_attention import (
    fused_inkling_relative_attention_compile,
    fused_inkling_relative_attention_inference,
    fused_inkling_relative_attention_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_inkling_relative_attention_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_inkling_relative_attention_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        B, H, L, D = tc["B"], tc["H"], tc["L"], tc["D"]
        atol = 3e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 2e-3)
        rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 2e-3)

        q = torch.randn((B, H, L, D), device=device, dtype=dtype) * 0.2
        k = torch.randn((B, H, L, D), device=device, dtype=dtype) * 0.2
        v = torch.randn((B, H, L, D), device=device, dtype=dtype) * 0.2
        rel_bias = torch.randn((B, H, L), device=device, dtype=dtype) * 0.1
        slopes = torch.linspace(0.01, 0.25, H, device=device, dtype=torch.float32)
        sink_logits = torch.randn((H,), device=device, dtype=dtype) * 0.5

        ref_y = reference_forward(q, k, v, rel_bias, slopes, sink_logits)
        inf_y = fused_inkling_relative_attention_inference(q, k, v, rel_bias, slopes, sink_logits)
        inf_pass = bool(torch.allclose(inf_y, ref_y, atol=atol, rtol=rtol))

        q_r, k_r, v_r = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        rb_r, sk_r = rel_bias.clone().requires_grad_(True), sink_logits.clone().requires_grad_(True)
        do = torch.randn_like(ref_y) * 0.2
        reference_forward(q_r, k_r, v_r, rb_r, slopes, sk_r).backward(do)

        q_t, k_t, v_t = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        rb_t, sk_t = rel_bias.clone().requires_grad_(True), sink_logits.clone().requires_grad_(True)
        fused_inkling_relative_attention_training(q_t, k_t, v_t, rb_t, slopes, sk_t).backward(do)

        bwd_atol = 1e-1 if dtype == torch.bfloat16 else (5e-2 if dtype == torch.float16 else 5e-3)
        bwd_rtol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 5e-3
        tr_pass = all(
            bool(torch.allclose(a, b, atol=bwd_atol, rtol=bwd_rtol))
            for a, b in [
                (q_t.grad, q_r.grad),
                (k_t.grad, k_r.grad),
                (v_t.grad, v_r.grad),
                (rb_t.grad, rb_r.grad),
                (sk_t.grad, sk_r.grad),
            ]
        )

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            comp_y = compiled_fn(q, k, v, rel_bias, slopes, sink_logits)
            comp_mode = "fullgraph"
        else:
            comp_y = fused_inkling_relative_attention_compile(q, k, v, rel_bias, slopes, sink_logits)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(comp_y, ref_y, atol=atol, rtol=rtol))

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append(
            {
                "B": B,
                "H": H,
                "L": L,
                "D": D,
                "dtype": tc["dtype"],
                "inference_passed": inf_pass,
                "training_passed": tr_pass,
                "compile_passed": comp_pass,
                "compile_mode": comp_mode,
                "passed": passed,
            }
        )

    print(json.dumps({"op": "fused_inkling_relative_attention", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
