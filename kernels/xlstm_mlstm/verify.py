import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "torch-ext"))
sys.path.insert(0, str(ROOT))

from xlstm_mlstm import xlstm_mlstm_forward_triton, xlstm_mlstm_training, xlstm_mlstm_compile
from reference import reference_xlstm_mlstm, make_mlstm_inputs


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cases = [
        {"B": 2, "H": 4, "L": 128, "DK": 64, "DV": 64, "dtype": "float32"},
        {"B": 2, "H": 8, "L": 256, "DK": 64, "DV": 64, "dtype": "float16"},
        {"B": 2, "H": 8, "L": 256, "DK": 64, "DV": 128, "dtype": "bfloat16"},
    ]
    results = []
    all_passed = True

    for c in cases:
        dtype = getattr(torch, c["dtype"])
        q, k, v, ig, fg = make_mlstm_inputs(c["B"], c["H"], c["L"], c["DK"], c["DV"], dtype, device)
        atol = 5e-2 if dtype == torch.bfloat16 else 2e-2
        rtol = 2e-2 if dtype == torch.bfloat16 else 1e-2

        ref_out, (ref_c, ref_n, ref_m) = reference_xlstm_mlstm(q, k, v, ig, fg, return_last_states=True)
        inf_out, (inf_c, inf_n, inf_m) = xlstm_mlstm_forward_triton(q, k, v, ig, fg, return_last_states=True)
        inf_ok = (
            torch.allclose(inf_out, ref_out, atol=atol, rtol=rtol)
            and torch.allclose(inf_c, ref_c, atol=atol * 2, rtol=rtol * 2)
            and torch.allclose(inf_n, ref_n, atol=atol * 2, rtol=rtol * 2)
            and torch.allclose(inf_m, ref_m, atol=1e-3, rtol=1e-3)
        )

        # Training (fwd + bwd all 5 grads)
        dy = torch.randn_like(ref_out) * 0.25
        ref_in = [t.detach().clone().requires_grad_(True) for t in (q, k, v, ig, fg)]
        tr_in = [t.detach().clone().requires_grad_(True) for t in (q, k, v, ig, fg)]
        reference_xlstm_mlstm(*ref_in).backward(dy)
        xlstm_mlstm_training(*tr_in).backward(dy)
        train_ok = all(
            torch.allclose(a.grad, b.grad, atol=atol, rtol=rtol) for a, b in zip(tr_in, ref_in)
        )

        comp_fn = torch.compile(xlstm_mlstm_compile, fullgraph=True)
        comp_out = comp_fn(q, k, v, ig, fg)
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

    print(json.dumps({"op": "xlstm_mlstm", "device": device, "all_passed": all_passed, "cases": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
