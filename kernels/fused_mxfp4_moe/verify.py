import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "torch-ext"))
sys.path.insert(0, str(ROOT))

from fused_mxfp4_moe import (
    fused_mxfp4_moe_inference,
    fused_mxfp4_moe_training,
    fused_mxfp4_moe_compile,
)
from reference import reference_mxfp4_moe, make_mxfp4_inputs


def main():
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
        atol = 5e-2 if dtype == torch.bfloat16 else (2e-2 if dtype == torch.float16 else 5e-3)
        rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 5e-3)

        # 1. Inference
        ref_out = reference_mxfp4_moe(x, wb, ws, offs)
        inf_out = fused_mxfp4_moe_inference(x, wb, ws, offs)
        inf_ok = torch.allclose(inf_out, ref_out, atol=atol, rtol=rtol)

        # 2. Training (fwd + bwd dX)
        x_ref = x.detach().clone().requires_grad_(True)
        x_tr = x.detach().clone().requires_grad_(True)
        dy = torch.randn_like(ref_out)
        ref_y = reference_mxfp4_moe(x_ref, wb, ws, offs)
        ref_y.backward(dy)
        tr_y = fused_mxfp4_moe_training(x_tr, wb, ws, offs)
        tr_y.backward(dy)
        train_ok = (
            torch.allclose(tr_y, ref_y, atol=atol, rtol=rtol)
            and torch.allclose(x_tr.grad, x_ref.grad, atol=atol, rtol=rtol)
        )

        # 3. Compile (fullgraph=True)
        comp_fn = torch.compile(fused_mxfp4_moe_compile, fullgraph=True)
        x_c = x.detach().clone().requires_grad_(True)
        comp_y = comp_fn(x_c, wb, ws, offs)
        comp_y.backward(dy)
        comp_ok = (
            torch.allclose(comp_y, ref_y, atol=atol, rtol=rtol)
            and torch.allclose(x_c.grad, x_ref.grad, atol=atol, rtol=rtol)
        )

        passed = bool(inf_ok and train_ok and comp_ok)
        all_passed = all_passed and passed
        results.append({
            **c,
            "inference_passed": bool(inf_ok),
            "training_passed": bool(train_ok),
            "compile_passed": bool(comp_ok),
            "compile_mode": "fullgraph",
            "max_fwd_diff": float((inf_out.float() - ref_out.float()).abs().max().item()),
            "max_dx_diff": float((x_tr.grad.float() - x_ref.grad.float()).abs().max().item()),
            "passed": passed,
        })

    print(json.dumps({"op": "fused_mxfp4_moe", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
