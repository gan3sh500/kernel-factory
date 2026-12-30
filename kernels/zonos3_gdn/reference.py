import math
import torch
import torch.nn.functional as F


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def reference_zonos3_gdn_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float = 1e-6,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
):
    """Exact PyTorch reference matching transformers Zonos3MiniGatedDeltaNet / Zonos3SmallGatedDeltaNet."""
    B, L, HK, DK = q.shape
    _, _, HV, DV = v.shape
    in_dtype = q.dtype

    beta = b.float().sigmoid()
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())

    qf = l2norm(q.float()) * (1.0 / math.sqrt(DK))
    kf = l2norm(k.float())
    vf = v.float()

    if HV != HK:
        rep = HV // HK
        qf = qf.repeat_interleave(rep, dim=2)
        kf = kf.repeat_interleave(rep, dim=2)

    S = (
        initial_state.float().clone()
        if initial_state is not None
        else torch.zeros((B, HV, DK, DV), device=q.device, dtype=torch.float32)
    )
    outs = []
    for t in range(L):
        qt = qf[:, t]       # (B, HV, DK)
        kt = kf[:, t]       # (B, HV, DK)
        vt = vf[:, t]       # (B, HV, DV)
        gt = g[:, t].exp()  # (B, HV)
        bt = beta[:, t]     # (B, HV)

        S = S * gt[:, :, None, None]
        kv_mem = (S * kt[:, :, :, None]).sum(dim=2)  # (B, HV, DV)
        delta = (vt - kv_mem) * bt[:, :, None]
        S = S + kt[:, :, :, None] * delta[:, :, None, :]
        ot = (S * qt[:, :, :, None]).sum(dim=2)      # (B, HV, DV)
        outs.append(ot)

    core = torch.stack(outs, dim=1)  # (B, L, HV, DV)
    # RMSNormGated(core, z)
    var = (core * core).mean(dim=-1, keepdim=True)
    normed = core * torch.rsqrt(var + norm_eps) * norm_weight.float() * F.silu(z.float())
    return normed.to(in_dtype), (S if output_final_state else None)


def make_zonos3_inputs(B: int, L: int, HK: int, HV: int, DK: int, DV: int, dtype: torch.dtype, device: str = "cuda"):
    torch.manual_seed(42)
    q = torch.randn((B, L, HK, DK), device=device, dtype=dtype) * 0.5
    k = torch.randn((B, L, HK, DK), device=device, dtype=dtype) * 0.5
    v = torch.randn((B, L, HV, DV), device=device, dtype=dtype) * 0.5
    a = torch.randn((B, L, HV), device=device, dtype=dtype) * 0.5
    b = torch.randn((B, L, HV), device=device, dtype=dtype) * 0.5
    A_log = torch.log(torch.empty((HV,), device=device, dtype=torch.float32).uniform_(0.1, 2.0))
    dt_bias = torch.ones((HV,), device=device, dtype=torch.float32) * 0.5
    z = torch.randn((B, L, HV, DV), device=device, dtype=dtype) * 0.5
    norm_weight = torch.ones((DV,), device=device, dtype=dtype)
    return q, k, v, a, b, A_log, dt_bias, z, norm_weight
