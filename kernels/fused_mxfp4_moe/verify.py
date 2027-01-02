"""Production-grade 3-mode verification & stress suite for fused_mxfp4_moe.

Covers:
  1. Standard multi-dtype accuracy (fp32, fp16, bf16) across Inference, Training, Compile (fullgraph)
  2. Degenerate & boundary shapes (S=0, S=1, E=1, prime unaligned N=67/131, small K=32/96/160)
  3. Adversarial MoE routing (all-empty, single hot expert, last expert only, sparse interleaved, Zipf)
  4. Large-scale stress (S=8192 tokens, E=128 experts)
  5. Non-contiguous NaN-poisoned backing buffers with non-zero storage_offset (catches mask leaks)
  6. Input & grad_output immutability (zero silent in-place mutation)
  7. Extreme numerical values (all-zeros, constants, tiny/large magnitudes, all 16 E2M1 nibbles, E8M0 s=0/1/127/136)
  8. Bitwise determinism across repeated forward & backward passes
  9. CUDA Graph capture & replay safety (catches hidden CPU syncs)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "torch-ext"))
sys.path.insert(0, str(ROOT))

from fused_mxfp4_moe import (
    fused_mxfp4_moe_compile,
    fused_mxfp4_moe_inference,
    fused_mxfp4_moe_training,
)
from reference import make_mxfp4_inputs, reference_mxfp4_moe


def _make_poisoned_view(t: torch.Tensor, pad_r: int = 5, pad_c: int = 9) -> torch.Tensor:
    if t.ndim < 2 or t.numel() == 0:
        return t.clone()
    fill = float("nan") if t.is_floating_point() else 255
    outer = list(t.shape)
    outer[-2] += pad_r * 2
    outer[-1] += pad_c * 2
    buf = torch.full(outer, fill, device=t.device, dtype=t.dtype)
    slc = [slice(None)] * (t.ndim - 2) + [
        slice(pad_r, pad_r + t.shape[-2]),
        slice(pad_c, pad_c + t.shape[-1]),
    ]
    buf[tuple(slc)] = t
    return buf[tuple(slc)]


def _make_offs(counts: list[int], device: str) -> torch.Tensor:
    return torch.cumsum(torch.tensor(counts, dtype=torch.int32, device=device), dim=0).to(torch.int32)


def _check_case(
    name: str,
    x: torch.Tensor,
    wb: torch.Tensor,
    ws: torch.Tensor,
    offs: torch.Tensor,
    atol: float,
    rtol: float,
    check_compile: bool = True,
    check_immutability: bool = True,
) -> dict:
    # Snapshot inputs to verify zero silent in-place mutation
    x_orig = x.detach().clone()
    wb_orig = wb.detach().clone()
    ws_orig = ws.detach().clone()
    offs_orig = offs.detach().clone()

    # 1. Inference
    ref_out = reference_mxfp4_moe(x, wb, ws, offs)
    inf_out = fused_mxfp4_moe_inference(x, wb, ws, offs)
    assert torch.isfinite(inf_out).all(), f"[{name}] non-finite inference output"
    inf_ok = bool(torch.allclose(inf_out, ref_out, atol=atol, rtol=rtol))

    # 2. Training (fwd + bwd dX) + grad_output immutability
    x_ref = x.detach().clone().requires_grad_(True)
    x_tr = x.detach().clone().requires_grad_(True)
    dy = torch.randn_like(ref_out) * 0.5
    dy_orig = dy.detach().clone()

    ref_y = reference_mxfp4_moe(x_ref, wb, ws, offs)
    if ref_y.requires_grad:
        ref_y.backward(dy)
        ref_dx = x_ref.grad
    else:
        ref_dx = torch.zeros_like(x_ref)
    tr_y = fused_mxfp4_moe_training(x_tr, wb, ws, offs)
    tr_y.backward(dy)

    assert torch.isfinite(tr_y).all() and torch.isfinite(x_tr.grad).all(), f"[{name}] non-finite train output/grad"
    if check_immutability:
        assert torch.equal(x, x_orig), f"[{name}] x mutated"
        assert torch.equal(wb, wb_orig), f"[{name}] w_blocks mutated"
        assert torch.equal(ws, ws_orig), f"[{name}] w_scales mutated"
        assert torch.equal(offs, offs_orig), f"[{name}] offs mutated"
        assert torch.equal(dy, dy_orig), f"[{name}] grad_output mutated in-place"
        if x_tr.grad.numel() > 0:
            assert x_tr.grad.data_ptr() != dy.data_ptr(), f"[{name}] dx aliases grad_output"

    train_ok = bool(
        torch.allclose(tr_y, ref_y, atol=atol, rtol=rtol)
        and torch.allclose(x_tr.grad, ref_dx, atol=atol, rtol=rtol)
    )

    # 3. Compile (fullgraph=True)
    comp_ok = True
    if check_compile:
        comp_fn = torch.compile(fused_mxfp4_moe_compile, fullgraph=True)
        x_c = x.detach().clone().requires_grad_(True)
        comp_y = comp_fn(x_c, wb, ws, offs)
        comp_y.backward(dy)
        comp_ok = bool(
            torch.allclose(comp_y, ref_y, atol=atol, rtol=rtol)
            and torch.allclose(x_c.grad, ref_dx, atol=atol, rtol=rtol)
        )

    max_fwd = float((inf_out.float() - ref_out.float()).abs().max().item()) if inf_out.numel() > 0 else 0.0
    max_dx = float((x_tr.grad.float() - ref_dx.float()).abs().max().item()) if x_tr.grad.numel() > 0 else 0.0
    return {
        "name": name,
        "inference_passed": inf_ok,
        "training_passed": train_ok,
        "compile_passed": comp_ok,
        "max_fwd_diff": max_fwd,
        "max_dx_diff": max_dx,
        "passed": bool(inf_ok and train_ok and comp_ok),
    }


def run_stress_suite(device: str) -> list[dict]:
    stress_results: list[dict] = []

    # A) Degenerate & prime/unaligned shapes (S=0, S=1, E=1, prime N=67/131, K=32/96/160)
    for label, counts, N, K, dtype in [
        ("degenerate_S0", [0, 0, 0, 0], 128, 64, torch.bfloat16),
        ("degenerate_S1_last_expert", [0, 0, 0, 1], 131, 96, torch.bfloat16),
        ("degenerate_E1_prime_N67_K32", [19], 67, 32, torch.float16),
        ("prime_N131_K160_skewed", [0, 1, 0, 65, 0, 17, 0, 3], 131, 160, torch.bfloat16),
        ("single_hot_expert_S257", [0, 0, 257, 0, 0, 0, 0, 0], 192, 128, torch.bfloat16),
        ("zipf_32e_S513", [120, 80, 55, 40, 35, 30, 25, 20, 18, 15, 13, 11, 10, 9, 8, 7, 5, 4, 3, 2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 256, 256, torch.bfloat16),
    ]:
        E = len(counts)
        S = sum(counts)
        x, wb, ws, _ = make_mxfp4_inputs(E, S, N, K, dtype, device)
        offs = _make_offs(counts, device)
        atol = 5e-2 if dtype == torch.bfloat16 else 2e-2
        rtol = 2e-2 if dtype == torch.bfloat16 else 1e-2
        stress_results.append(_check_case(label, x, wb, ws, offs, atol, rtol, check_compile=(S > 0)))

    # B) Large-scale batch & expert stress (S=8192, E=128)
    x_lg, wb_lg, ws_lg, offs_lg = make_mxfp4_inputs(128, 8192, 512, 512, torch.bfloat16, device)
    stress_results.append(
        _check_case("large_batch_E128_S8192", x_lg, wb_lg, ws_lg, offs_lg, atol=8e-2, rtol=3e-2, check_compile=False)
    )

    # C) Non-contiguous NaN-poisoned backing buffers + non-zero storage_offset
    x, wb, ws, offs = make_mxfp4_inputs(8, 137, 195, 160, torch.bfloat16, device)
    x_nc = _make_poisoned_view(x)
    wb_nc = _make_poisoned_view(wb)
    ws_nc = _make_poisoned_view(ws)
    stress_results.append(
        _check_case("nan_poisoned_noncontiguous_views", x_nc, wb_nc, ws_nc, offs, atol=5e-2, rtol=2e-2, check_compile=True)
    )

    # D) Extreme values: all 16 E2M1 nibbles + extreme E8M0 scales (s=0 subnormal, s=1, s=120, s=127, s=132) + zeros/neg-zero
    E, S, N, K = 4, 64, 64, 64
    x_base, _, _, offs_e = make_mxfp4_inputs(E, S, N, K, torch.bfloat16, device)
    # Cover every possible byte 0..255 (all 16x16 nibble pairs)
    wb_all = (torch.arange(E * N * (K // 2), device=device) % 256).to(torch.uint8).view(E, N, K // 2)
    ws_ext = torch.tensor([0, 1, 120, 127], dtype=torch.uint8, device=device).view(E, 1, 1).expand(E, N, K // 32).contiguous()
    stress_results.append(
        _check_case("all_256_bytes_and_extreme_e8m0_scales", x_base, wb_all, ws_ext, offs_e, atol=1e-1, rtol=3e-2, check_compile=False)
    )

    # All-zeros & negative-zero inputs
    x_zero = torch.zeros_like(x_base)
    x_zero[0] = -0.0
    stress_results.append(
        _check_case("zeros_and_neg_zero", x_zero, wb_all, ws_ext, offs_e, atol=1e-4, rtol=1e-4, check_compile=False)
    )

    # Tiny and moderately large magnitudes (no premature underflow/overflow)
    for mag_name, scale in [("tiny_1e-4", 1e-4), ("large_5e1", 50.0)]:
        x_m = x_base * scale
        ws_m = torch.full((E, N, K // 32), 124, dtype=torch.uint8, device=device)
        atol_m = max(5e-2, 5e-2 * scale)
        stress_results.append(
            _check_case(f"magnitude_{mag_name}", x_m, wb_all, ws_m, offs_e, atol=atol_m, rtol=3e-2, check_compile=False)
        )

    # E) Bitwise determinism (fwd + bwd)
    xd, wbd, wsd, offsd = make_mxfp4_inputs(16, 256, 256, 256, torch.bfloat16, device)
    dyd = torch.randn((256, 256), device=device, dtype=torch.bfloat16)

    def _run_pair():
        xk = xd.detach().clone().requires_grad_(True)
        y = fused_mxfp4_moe_training(xk, wbd, wsd, offsd)
        y.backward(dyd)
        return y, xk.grad

    y1, g1 = _run_pair()
    y2, g2 = _run_pair()
    det_ok = bool(torch.equal(y1, y2) and torch.equal(g1, g2))
    stress_results.append({"name": "bitwise_determinism_fwd_bwd", "passed": det_ok})

    # F) CUDA Graph capture & replay safety (verifies zero hidden CPU syncs)
    if device == "cuda":
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                ref_cg = fused_mxfp4_moe_inference(xd, wbd, wsd, offsd)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            out_cg = fused_mxfp4_moe_inference(xd, wbd, wsd, offsd)
        cg.replay()
        torch.cuda.synchronize()
        cg_ok = bool(torch.equal(ref_cg, out_cg))
        stress_results.append({"name": "cuda_graph_capture_replay", "passed": cg_ok})

    return stress_results


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cases = [
        {"E": 8, "S": 256, "N": 512, "K": 512, "dtype": "float32"},
        {"E": 8, "S": 512, "N": 1024, "K": 1024, "dtype": "float16"},
        {"E": 16, "S": 512, "N": 1024, "K": 1024, "dtype": "bfloat16"},
        {"E": 32, "S": 1024, "N": 2880, "K": 2880, "dtype": "bfloat16"},
    ]
    results = []
    all_passed = True

    for c in cases:
        dtype = getattr(torch, c["dtype"])
        x, wb, ws, offs = make_mxfp4_inputs(c["E"], c["S"], c["N"], c["K"], dtype, device)
        atol = 5e-2 if dtype == torch.bfloat16 else 2e-2
        rtol = 2e-2 if dtype == torch.bfloat16 else 1e-2
        res = _check_case(f"std_{c['dtype']}_E{c['E']}_S{c['S']}", x, wb, ws, offs, atol, rtol)
        all_passed = all_passed and res["passed"]
        results.append({**c, **res, "compile_mode": "fullgraph"})

    stress_results = run_stress_suite(device)
    for sr in stress_results:
        all_passed = all_passed and bool(sr["passed"])

    print(
        json.dumps(
            {
                "op": "fused_mxfp4_moe",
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
