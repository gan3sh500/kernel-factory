"""Standalone 3-mode verification for fused_topk_topp_sampling."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_topk_topp_sampling import (
    fused_topk_topp_sampling_compile,
    fused_topk_topp_sampling_inference,
    fused_topk_topp_sampling_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_topk_topp_sampling_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_topk_topp_sampling_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        B, V, K = tc["B"], tc["V"], tc["top_k"]
        torch.manual_seed(42)
        logits = torch.randn((B, V), device=device, dtype=dtype)
        u = torch.rand((B, K), device=device, dtype=torch.float32).clamp(1e-4, 1.0 - 1e-4)

        ref_y = reference_forward(logits, u, top_k=K)
        inf_y = fused_topk_topp_sampling_inference(logits, u, top_k=K)
        inf_pass = bool(torch.equal(inf_y, ref_y))

        tr_y = fused_topk_topp_sampling_training(logits, u, top_k=K)
        tr_pass = bool(torch.equal(tr_y, ref_y))

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            comp_y = compiled_fn(logits, u, top_k=K)
            comp_mode = "fullgraph"
        else:
            comp_y = fused_topk_topp_sampling_compile(logits, u, top_k=K)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.equal(comp_y, ref_y))

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append(
            {
                "B": B,
                "V": V,
                "top_k": K,
                "dtype": tc["dtype"],
                "inference_passed": inf_pass,
                "training_passed": tr_pass,
                "compile_passed": comp_pass,
                "compile_mode": comp_mode,
                "passed": passed,
            }
        )

    print(json.dumps({"op": "fused_topk_topp_sampling", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
