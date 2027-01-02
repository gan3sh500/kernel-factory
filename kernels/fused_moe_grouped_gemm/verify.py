"""Production-grade 3-mode verification & stress suite for fused_moe_grouped_gemm.

Covers standard fp32/fp16/bf16 cases plus degenerate shapes (M=0, M=1, E=1, prime K/N),
adversarial MoE routing (all-empty, single-hot, sparse-interleaved, Zipf), large-scale
E=256 / M=8192 int64-stride stress, NaN-poisoned non-contiguous views, input/grad_output
immutability, extreme numerical magnitudes, bitwise determinism, and CUDA Graph safety.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "torch-ext"))

import torch
from fused_moe_grouped_gemm import (
    fused_moe_grouped_gemm_compile,
    fused_moe_grouped_gemm_inference,
    fused_moe_grouped_gemm_training,
)
from reference import get_test_cases, make_grouped_inputs, reference_forward

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def _make_poisoned_view(t: torch.Tensor, pad_r: int = 5, pad_c: int = 9) -> torch.Tensor:
    if t.ndim < 2 or t.numel() == 0:
        return t.clone()
    outer = list(t.shape)
    outer[-2] += pad_r * 2
    outer[-1] += pad_c * 2
    buf = torch.full(outer, float("nan"), device=t.device, dtype=t.dtype)
    slc = [slice(None)] * (t.ndim - 2) + [
        slice(pad_r, pad_r + t.shape[-2]),
        slice(pad_c, pad_c + t.shape[-1]),
    ]
    buf[tuple(slc)] = t
    return buf[tuple(slc)]


def _offsets_from_counts(counts: list[int], device: str) -> torch.Tensor:
    c = torch.tensor(counts, dtype=torch.int32, device=device)
    offs = torch.zeros(len(counts) + 1, dtype=torch.int32, device=device)
    offs[1:] = torch.cumsum(c, dim=0)
    return offs


def _run_case(
    name: str,
    x: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
    dtype: torch.dtype,
    device: str,
    compiled_fn,
    check_compile: bool = True,
) -> dict:
    atol = 3e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 2e-3)
    rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 2e-3)
    bwd_atol = 1e-1 if dtype == torch.bfloat16 else (5e-2 if dtype == torch.float16 else 5e-3)
    bwd_rtol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 5e-3

    max_m = int((offsets[1:] - offsets[:-1]).max().item()) if offsets.numel() > 1 else 0

    x_orig, w_orig, off_orig = x.detach().clone(), w.detach().clone(), offsets.detach().clone()
    ref_y = reference_forward(x, w, offsets)
    inf_y = fused_moe_grouped_gemm_inference(x, w, offsets, max_m)
    assert torch.isfinite(inf_y).all(), f"[{name}] non-finite inference output"
    inf_pass = bool(torch.allclose(inf_y, ref_y, atol=atol, rtol=rtol))

    x_r, w_r = x.detach().clone().requires_grad_(True), w.detach().clone().requires_grad_(True)
    dy = torch.randn_like(ref_y) * 0.1
    dy_orig = dy.detach().clone()
    ref_tr = reference_forward(x_r, w_r, offsets)
    if ref_tr.requires_grad:
        ref_tr.backward(dy)
        ref_dx, ref_dw = x_r.grad, w_r.grad
    else:
        ref_dx, ref_dw = torch.zeros_like(x_r), torch.zeros_like(w_r)

    x_t, w_t = x.detach().clone().requires_grad_(True), w.detach().clone().requires_grad_(True)
    fused_moe_grouped_gemm_training(x_t, w_t, offsets, max_m).backward(dy)

    assert torch.isfinite(x_t.grad).all() and torch.isfinite(w_t.grad).all(), f"[{name}] non-finite grad"
    assert torch.equal(x, x_orig) and torch.equal(w, w_orig) and torch.equal(offsets, off_orig), f"[{name}] input mutated"
    assert torch.equal(dy, dy_orig), f"[{name}] grad_output mutated in-place"

    tr_pass = bool(torch.allclose(x_t.grad, ref_dx, atol=bwd_atol, rtol=bwd_rtol)) and bool(
        torch.allclose(w_t.grad, ref_dw, atol=bwd_atol, rtol=bwd_rtol)
    )

    bf16_ok = (dtype != torch.bfloat16) or (device == "cuda" and torch.cuda.get_device_capability()[0] >= 8)
    comp_mode = "skipped"
    comp_pass = True
    if check_compile:
        if device == "cuda" and hasattr(torch, "compile") and bf16_ok:
            comp_y = compiled_fn(x, w, offsets, max_m)
            comp_mode = "fullgraph"
        else:
            comp_y = fused_moe_grouped_gemm_compile(x, w, offsets, max_m)
            comp_mode = "eager_fallback_bf16_unsupported" if not bf16_ok else "eager"
        comp_pass = bool(torch.allclose(comp_y, ref_y, atol=atol, rtol=rtol))

    return {
        "name": name,
        "inference_passed": inf_pass,
        "training_passed": tr_pass,
        "compile_passed": comp_pass,
        "compile_mode": comp_mode,
        "passed": bool(inf_pass and tr_pass and comp_pass),
    }


def run_stress_suite(device: str, compiled_fn) -> list[dict]:
    torch.manual_seed(7)
    out: list[dict] = []

    # 1) Degenerate & prime unaligned shapes + skewed MoE routing
    for label, counts, K, N, dtype in [
        ("degenerate_M0", [0, 0, 0, 0], 64, 64, torch.bfloat16),
        ("degenerate_M1_last_expert", [0, 0, 0, 1], 67, 131, torch.bfloat16),
        ("degenerate_E1_prime_K67_N73", [19], 67, 73, torch.float16),
        ("sparse_interleaved_prime", [0, 1, 0, 65, 0, 17, 0, 3], 131, 97, torch.bfloat16),
        ("single_hot_expert_M257", [0, 0, 257, 0, 0, 0, 0, 0], 128, 192, torch.bfloat16),
    ]:
        if device == "cpu" and dtype == torch.float16:
            continue
        E, M = len(counts), sum(counts)
        x = torch.randn((M, K), device=device, dtype=dtype) * 0.25
        w = torch.randn((E, N, K), device=device, dtype=dtype) * 0.25
        offs = _offsets_from_counts(counts, device)
        out.append(_run_case(label, x, w, offs, dtype, device, compiled_fn, check_compile=(M > 0)))

    # 2) Large-scale E=256 / M=8192 int64 expert-stride stress
    x_lg, w_lg, offs_lg = make_grouped_inputs(8192, 256, 512, 256, device, torch.bfloat16)
    out.append(_run_case("large_E256_M8192_int64_stride", x_lg, w_lg, offs_lg, torch.bfloat16, device, compiled_fn, check_compile=False))

    # 3) NaN-poisoned non-contiguous views (non-zero storage_offset & wide stride)
    x_b, w_b, offs_b = make_grouped_inputs(137, 8, 131, 97, device, torch.bfloat16)
    out.append(
        _run_case(
            "nan_poisoned_noncontiguous_views",
            _make_poisoned_view(x_b),
            _make_poisoned_view(w_b),
            offs_b,
            torch.bfloat16,
            device,
            compiled_fn,
            check_compile=True,
        )
    )

    # 4) Extreme values: zeros, -0.0, tiny (1e-4)
    x_z = torch.zeros_like(x_b)
    x_z[0] = -0.0
    out.append(_run_case("zeros_and_neg_zero", x_z, w_b, offs_b, torch.bfloat16, device, compiled_fn, check_compile=False))
    out.append(_run_case("tiny_magnitude_1e-4", x_b * 1e-4, w_b * 1e-4, offs_b, torch.bfloat16, device, compiled_fn, check_compile=False))

    # 5) Bitwise determinism (fwd + bwd)
    xd, wd, offsd = make_grouped_inputs(256, 16, 256, 256, device, torch.bfloat16)
    max_md = int((offsd[1:] - offsd[:-1]).max().item())
    dyd = torch.randn((256, 256), device=device, dtype=torch.bfloat16) * 0.1

    def _pair():
        xt, wt = xd.clone().requires_grad_(True), wd.clone().requires_grad_(True)
        y = fused_moe_grouped_gemm_training(xt, wt, offsd, max_md)
        y.backward(dyd)
        return y, xt.grad, wt.grad

    a1, b1, c1 = _pair()
    a2, b2, c2 = _pair()
    out.append({"name": "bitwise_determinism_fwd_bwd", "passed": bool(torch.equal(a1, a2) and torch.equal(b1, b2) and torch.equal(c1, c2))})

    # 6) CUDA Graph capture & replay
    if device == "cuda":
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                ref_cg = fused_moe_grouped_gemm_inference(xd, wd, offsd, max_md)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            out_cg = fused_moe_grouped_gemm_inference(xd, wd, offsd, max_md)
        cg.replay()
        torch.cuda.synchronize()
        out.append({"name": "cuda_graph_capture_replay", "passed": bool(torch.equal(ref_cg, out_cg))})

    return out


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compiled_fn = (
        torch.compile(fused_moe_grouped_gemm_compile, fullgraph=True)
        if (device == "cuda" and hasattr(torch, "compile"))
        else fused_moe_grouped_gemm_compile
    )
    results = []
    all_passed = True

    for tc in get_test_cases():
        dtype = DTYPE_MAP[tc["dtype"]]
        if device == "cpu" and dtype == torch.float16:
            continue
        M, E, K, N = tc["M"], tc["E"], tc["K"], tc["N"]
        x, w, offsets = make_grouped_inputs(M, E, K, N, device, dtype)
        res = _run_case(f"std_{tc['dtype']}_M{M}_E{E}", x, w, offsets, dtype, device, compiled_fn)
        all_passed = all_passed and res["passed"]
        results.append({"M": M, "E": E, "K": K, "N": N, "dtype": tc["dtype"], **res})

    stress_results = run_stress_suite(device, compiled_fn)
    for sr in stress_results:
        all_passed = all_passed and bool(sr["passed"])

    print(
        json.dumps(
            {
                "op": "fused_moe_grouped_gemm",
                "device": device,
                "all_passed": all_passed,
                "cases": results,
                "stress_cases": stress_results,
            },
            indent=2,
        )
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
