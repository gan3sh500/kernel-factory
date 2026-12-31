import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "torch-ext"))
sys.path.insert(0, str(ROOT))

from zonos3_gdn import zonos3_gdn_forward_triton, zonos3_gdn_training, zonos3_gdn_compile
from reference import reference_zonos3_gdn_core, make_zonos3_inputs


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cases = [
        {"B": 2, "L": 128, "HK": 4, "HV": 8, "DK": 64, "DV": 64, "dtype": "float32"},
        {"B": 2, "L": 256, "HK": 4, "HV": 8, "DK": 64, "DV": 64, "dtype": "float16"},
        {"B": 2, "L": 256, "HK": 8, "HV": 16, "DK": 64, "DV": 64, "dtype": "bfloat16"},
    ]
    results = []
    all_passed = True

    for c in cases:
        dtype = getattr(torch, c["dtype"])
        args = make_zonos3_inputs(c["B"], c["L"], c["HK"], c["HV"], c["DK"], c["DV"], dtype, device)
        atol = 5e-2 if dtype == torch.bfloat16 else (2e-2 if dtype == torch.float16 else 1e-2)
        rtol = 2e-2 if dtype == torch.bfloat16 else 1e-2

        ref_out, ref_ht = reference_zonos3_gdn_core(*args, output_final_state=True)
        inf_out, inf_ht = zonos3_gdn_forward_triton(*args, output_final_state=True)
        inf_ok = torch.allclose(inf_out, ref_out, atol=atol, rtol=rtol) and torch.allclose(
            inf_ht, ref_ht, atol=atol * 2, rtol=rtol * 2
        )

        # Training (fwd + bwd all 9 grads)
        dy = torch.randn_like(ref_out) * 0.25
        ref_in = [t.detach().clone().requires_grad_(True) for t in args]
        tr_in = [t.detach().clone().requires_grad_(True) for t in args]
        reference_zonos3_gdn_core(*ref_in)[0].backward(dy)
        zonos3_gdn_training(*tr_in).backward(dy)
        train_ok = all(
            torch.allclose(a.grad, b.grad, atol=atol * 2, rtol=rtol * 2) for a, b in zip(tr_in, ref_in)
        )

        comp_fn = torch.compile(zonos3_gdn_compile, fullgraph=True)
        comp_out = comp_fn(*args)
        comp_ok = torch.allclose(comp_out, ref_out, atol=atol, rtol=rtol)

        passed = bool(inf_ok and train_ok and comp_ok)
        all_passed = all_passed and passed
        results.append({
            **c,
            "inference_passed": bool(inf_ok),
            "training_passed": bool(train_ok),
            "compile_passed": bool(comp_ok),
            "max_out_diff": float((inf_out.float() - ref_out.float()).abs().max().item()),
            "max_dq_diff": float((tr_in[0].grad.float() - ref_in[0].grad.float()).abs().max().item()),
            "passed": passed,
        })

    print(json.dumps({"op": "zonos3_gdn", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
