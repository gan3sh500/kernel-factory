"""Standalone 3-mode verification for fused_muon_newton_schulz."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_muon_newton_schulz import (
    fused_muon_newton_schulz_compile,
    fused_muon_newton_schulz_inference,
    fused_muon_newton_schulz_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_muon_newton_schulz_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_muon_newton_schulz_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        M, N, steps = tc["M"], tc["N"], tc["steps"]
        atol = 5e-2 if dtype == torch.bfloat16 else (2e-2 if dtype == torch.float16 else 5e-3)
        rtol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 5e-3

        G = torch.randn((M, N), device=device, dtype=dtype)
        ref_y = reference_forward(G, steps)
        inf_y = fused_muon_newton_schulz_inference(G, steps)
        inf_pass = bool(torch.allclose(inf_y, ref_y, atol=atol, rtol=rtol))

        tr_y = fused_muon_newton_schulz_training(G, steps)
        tr_pass = bool(torch.allclose(tr_y, ref_y, atol=atol, rtol=rtol))

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            comp_y = compiled_fn(G, steps)
            comp_mode = "fullgraph"
        else:
            comp_y = fused_muon_newton_schulz_compile(G, steps)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(comp_y, ref_y, atol=atol, rtol=rtol))

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append(
            {
                "M": M,
                "N": N,
                "steps": steps,
                "dtype": tc["dtype"],
                "inference_passed": inf_pass,
                "training_passed": tr_pass,
                "compile_passed": comp_pass,
                "compile_mode": comp_mode,
                "passed": passed,
            }
        )

    print(json.dumps({"op": "fused_muon_newton_schulz", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
