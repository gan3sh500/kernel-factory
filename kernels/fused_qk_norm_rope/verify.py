"""Standalone 3-mode verification for fused_qk_norm_rope."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_qk_norm_rope import (
    fused_qk_norm_rope_compile,
    fused_qk_norm_rope_inference,
    fused_qk_norm_rope_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_qk_norm_rope_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_qk_norm_rope_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        B, L, H_q, H_k, D = tc["B"], tc["L"], tc["H_q"], tc["H_k"], tc["D"]
        atol = 3e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-5)
        rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)

        q = torch.randn((B, L, H_q, D), device=device, dtype=dtype)
        k = torch.randn((B, L, H_k, D), device=device, dtype=dtype)
        qw = torch.randn((D,), device=device, dtype=dtype)
        kw = torch.randn((D,), device=device, dtype=dtype)
        angles = torch.randn((L, D // 2), device=device, dtype=torch.float32)
        cos, sin = angles.cos(), angles.sin()

        ref_q, ref_k = reference_forward(q, k, qw, kw, cos, sin)
        inf_q, inf_k = fused_qk_norm_rope_inference(q, k, qw, kw, cos, sin)
        inf_pass = bool(torch.allclose(inf_q, ref_q, atol=atol, rtol=rtol)) and bool(
            torch.allclose(inf_k, ref_k, atol=atol, rtol=rtol)
        )

        # Training fwd + bwd
        q_r, k_r = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
        qw_r, kw_r = qw.clone().requires_grad_(True), kw.clone().requires_grad_(True)
        dqo, dko = torch.randn_like(q), torch.randn_like(k)
        rq, rk = reference_forward(q_r, k_r, qw_r, kw_r, cos, sin)
        (rq * dqo).sum().backward()
        (rk * dko).sum().backward()

        q_t, k_t = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
        qw_t, kw_t = qw.clone().requires_grad_(True), kw.clone().requires_grad_(True)
        tq, tk = fused_qk_norm_rope_training(q_t, k_t, qw_t, kw_t, cos, sin)
        ((tq * dqo).sum() + (tk * dko).sum()).backward()

        bwd_atol = 1e-1 if dtype == torch.bfloat16 else (5e-2 if dtype == torch.float16 else 1e-4)
        bwd_rtol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-3
        # dqw/dkw sum over 65k+ elements where 1 bf16 ULP can be ~1.0-2.0
        w_atol = 2.0 if dtype == torch.bfloat16 else bwd_atol
        tr_pass = (
            bool(torch.allclose(q_t.grad, q_r.grad, atol=bwd_atol, rtol=bwd_rtol))
            and bool(torch.allclose(k_t.grad, k_r.grad, atol=bwd_atol, rtol=bwd_rtol))
            and bool(torch.allclose(qw_t.grad, qw_r.grad, atol=w_atol, rtol=bwd_rtol))
            and bool(torch.allclose(kw_t.grad, kw_r.grad, atol=w_atol, rtol=bwd_rtol))
        )

        # Compile
        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            cq, ck = compiled_fn(q, k, qw, kw, cos, sin)
            comp_mode = "fullgraph"
        else:
            cq, ck = fused_qk_norm_rope_compile(q, k, qw, kw, cos, sin)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(cq, ref_q, atol=atol, rtol=rtol)) and bool(
            torch.allclose(ck, ref_k, atol=atol, rtol=rtol)
        )

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append(
            {
                **tc,
                "inference_passed": inf_pass,
                "training_passed": tr_pass,
                "compile_passed": comp_pass,
                "compile_mode": comp_mode,
                "passed": passed,
            }
        )

    print(json.dumps({"op": "fused_qk_norm_rope", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
