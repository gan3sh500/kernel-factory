"""Standalone 3-mode verification for fused_rl_logp_entropy_kl."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_rl_logp_entropy_kl import (
    fused_rl_logp_entropy_kl_compile,
    fused_rl_logp_entropy_kl_inference,
    fused_rl_logp_entropy_kl_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_rl_logp_entropy_kl_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_rl_logp_entropy_kl_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        N, V = tc["N"], tc["V"]
        atol = 3e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)
        rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)

        logits = torch.randn((N, V), device=device, dtype=dtype)
        targets = torch.randint(0, V, (N,), device=device, dtype=torch.int64)
        ref_logp = torch.full((N,), -10.0, device=device, dtype=torch.float32) + torch.randn((N,), device=device) * 0.5

        r_lp, r_ent, r_kl = reference_forward(logits, targets, ref_logp)
        i_lp, i_ent, i_kl = fused_rl_logp_entropy_kl_inference(logits, targets, ref_logp)
        inf_pass = (
            bool(torch.allclose(i_lp, r_lp, atol=atol, rtol=rtol))
            and bool(torch.allclose(i_ent, r_ent, atol=atol, rtol=rtol))
            and bool(torch.allclose(i_kl, r_kl, atol=atol * 2, rtol=rtol))
        )

        l_r = logits.clone().requires_grad_(True)
        lp_r, ent_r, kl_r = reference_forward(l_r, targets, ref_logp)
        (lp_r.sum() + 0.01 * ent_r.sum() - 0.1 * kl_r.sum()).backward()

        l_t = logits.clone().requires_grad_(True)
        lp_t, ent_t, kl_t = fused_rl_logp_entropy_kl_training(l_t, targets, ref_logp)
        (lp_t.sum() + 0.01 * ent_t.sum() - 0.1 * kl_t.sum()).backward()

        bwd_atol = 5e-2 if dtype == torch.bfloat16 else (2e-2 if dtype == torch.float16 else 1e-4)
        bwd_rtol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-3
        tr_pass = bool(torch.allclose(l_t.grad, l_r.grad, atol=bwd_atol, rtol=bwd_rtol))

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            c_lp, c_ent, c_kl = compiled_fn(logits, targets, ref_logp)
            comp_mode = "fullgraph"
        else:
            c_lp, c_ent, c_kl = fused_rl_logp_entropy_kl_compile(logits, targets, ref_logp)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = (
            bool(torch.allclose(c_lp, r_lp, atol=atol, rtol=rtol))
            and bool(torch.allclose(c_ent, r_ent, atol=atol, rtol=rtol))
            and bool(torch.allclose(c_kl, r_kl, atol=atol * 2, rtol=rtol))
        )

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append(
            {
                "N": N,
                "V": V,
                "dtype": tc["dtype"],
                "inference_passed": inf_pass,
                "training_passed": tr_pass,
                "compile_passed": comp_pass,
                "compile_mode": comp_mode,
                "passed": passed,
            }
        )

    print(json.dumps({"op": "fused_rl_logp_entropy_kl", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
