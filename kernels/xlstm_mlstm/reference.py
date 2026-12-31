import math
import torch
import torch.nn.functional as F


def reference_xlstm_mlstm(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    igate: torch.Tensor,
    fgate: torch.Tensor,
    eps: float = 1e-6,
    return_last_states: bool = False,
):
    """Exact step-by-step PyTorch reference matching transformers/models/xlstm/modeling_xlstm.py."""
    B, H, L, DK = q.shape
    DV = v.shape[-1]
    in_dtype = q.dtype

    C = torch.zeros((B, H, DK, DV), device=q.device, dtype=torch.float32)
    n = torch.zeros((B, H, DK), device=q.device, dtype=torch.float32)
    m = torch.zeros((B, H, 1), device=q.device, dtype=torch.float32)

    scale = 1.0 / math.sqrt(DK)
    outs = []
    for t in range(L):
        qt = q[:, :, t].float() * scale
        kt = k[:, :, t].float()
        vt = v[:, :, t].float()
        it = igate[:, :, t : t + 1].float()
        ft = F.logsigmoid(fgate[:, :, t : t + 1].float())

        m_new = torch.maximum(ft + m, it)
        f_act = torch.exp(ft + m - m_new)
        i_act = torch.exp(it - m_new)

        C = f_act[:, :, :, None] * C + i_act[:, :, :, None] * (kt[:, :, :, None] * vt[:, :, None, :])
        n = f_act * n + i_act * kt
        m = m_new

        h_num = (qt[:, :, None, :] @ C).squeeze(2)
        qn = (qt * n).sum(dim=-1, keepdim=True)
        h_denom = torch.maximum(qn.abs(), torch.exp(-m)) + eps
        outs.append((h_num / h_denom).to(in_dtype))

    out = torch.stack(outs, dim=2)
    if return_last_states:
        return out, (C, n, m)
    return out


def make_mlstm_inputs(B: int, H: int, L: int, DK: int, DV: int, dtype: torch.dtype, device: str = "cuda"):
    torch.manual_seed(42)
    q = torch.randn((B, H, L, DK), device=device, dtype=dtype) * 0.5
    k = torch.randn((B, H, L, DK), device=device, dtype=dtype) * 0.5
    v = torch.randn((B, H, L, DV), device=device, dtype=dtype) * 0.5
    igate = torch.randn((B, H, L), device=device, dtype=dtype) * 0.5 - 1.0
    fgate = torch.randn((B, H, L), device=device, dtype=dtype) * 0.5 + 1.0
    return q, k, v, igate, fgate
