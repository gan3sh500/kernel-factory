"""Standalone 3-mode verification for fused_fp8_block_quant."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_fp8_block_quant import (
    fused_fp8_block_quant_compile,
    fused_fp8_block_quant_inference,
    fused_fp8_block_quant_training,
)
from reference import get_test_cases, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_fp8_block_quant_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_fp8_block_quant_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        rows, K, bs = tc["rows"], tc["K"], tc["block_size"]
        x = torch.randn((rows, K), device=device, dtype=dtype)

        ref_q, ref_s = reference_forward(x, bs)
        inf_q, inf_s = fused_fp8_block_quant_inference(x, bs)
        # 1 ULP in float8_e4m3fn (3 mantissa bits) is 12.5% (rtol=0.15)
        inf_pass = bool(torch.allclose(inf_s, ref_s, atol=1e-5, rtol=1e-4)) and bool(
            torch.allclose(inf_q.float(), ref_q.float(), atol=1.0, rtol=0.15)
        )

        # STE training mode check
        x_t = x.clone().requires_grad_(True)
        dy = torch.randn_like(x)
        y_t = fused_fp8_block_quant_training(x_t, bs)
        y_t.backward(dy)
        tr_pass = bool(torch.allclose(x_t.grad, dy, atol=1e-5, rtol=1e-5))

        bf16_ok = (dtype != torch.bfloat16) or (
            device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        )
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            comp_q, comp_s = compiled_fn(x, bs)
            comp_mode = "fullgraph"
        else:
            comp_q, comp_s = fused_fp8_block_quant_compile(x, bs)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(comp_s, ref_s, atol=1e-5, rtol=1e-4)) and bool(
            torch.allclose(comp_q.float(), ref_q.float(), atol=1.0, rtol=0.15)
        )

        passed = inf_pass and tr_pass and comp_pass
        all_passed = all_passed and passed
        results.append(
            {
                "rows": rows,
                "K": K,
                "block_size": bs,
                "dtype": tc["dtype"],
                "inference_passed": inf_pass,
                "training_passed": tr_pass,
                "compile_passed": comp_pass,
                "compile_mode": comp_mode,
                "passed": passed,
            }
        )

    print(json.dumps({"op": "fused_fp8_block_quant", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
