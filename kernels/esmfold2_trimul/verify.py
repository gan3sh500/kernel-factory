import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "torch-ext"))
sys.path.insert(0, str(ROOT))

from esmfold2_trimul import (
    esmfold2_trimul_core_inference,
    esmfold2_trimul_core_training,
    esmfold2_trimul_core_compile,
)
from reference import reference_trimul_core, make_trimul_inputs


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cases = [
        {"B": 1, "N": 128, "D": 64, "outgoing": True, "dtype": "float32"},
        {"B": 1, "N": 128, "D": 64, "outgoing": False, "dtype": "float16"},
        {"B": 1, "N": 256, "D": 128, "outgoing": True, "dtype": "bfloat16"},
        {"B": 1, "N": 256, "D": 128, "outgoing": False, "dtype": "bfloat16"},
    ]
    results = []
    all_passed = True

    for c in cases:
        dtype = getattr(torch, c["dtype"])
        bundled, vis = make_trimul_inputs(c["B"], c["N"], c["D"], dtype, device)
        atol = 5e-2 if dtype == torch.bfloat16 else 2e-2
        rtol = 2e-2 if dtype == torch.bfloat16 else 1e-2

        ref_out = reference_trimul_core(bundled, vis, c["outgoing"])
        inf_out = esmfold2_trimul_core_inference(bundled, vis, c["outgoing"])
        inf_ok = torch.allclose(inf_out, ref_out, atol=atol, rtol=rtol)

        b_ref = bundled.detach().clone().requires_grad_(True)
        b_tr = bundled.detach().clone().requires_grad_(True)
        dy = torch.randn_like(ref_out) * 0.25
        y_ref = reference_trimul_core(b_ref, vis, c["outgoing"])
        y_ref.backward(dy)
        y_tr = esmfold2_trimul_core_training(b_tr, vis, c["outgoing"])
        y_tr.backward(dy)
        train_ok = (
            torch.allclose(y_tr, y_ref, atol=atol, rtol=rtol)
            and torch.allclose(b_tr.grad, b_ref.grad, atol=atol, rtol=rtol)
        )

        comp_fn = torch.compile(esmfold2_trimul_core_compile, fullgraph=True)
        comp_out = comp_fn(bundled, vis, c["outgoing"])
        comp_ok = torch.allclose(comp_out, ref_out, atol=atol, rtol=rtol)

        passed = bool(inf_ok and train_ok and comp_ok)
        all_passed = all_passed and passed
        results.append({
            **c,
            "inference_passed": bool(inf_ok),
            "training_passed": bool(train_ok),
            "compile_passed": bool(comp_ok),
            "max_fwd_diff": float((inf_out.float() - ref_out.float()).abs().max().item()),
            "max_bwd_diff": float((b_tr.grad.float() - b_ref.grad.float()).abs().max().item()),
            "passed": passed,
        })

    print(json.dumps({"op": "esmfold2_trimul", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
