import torch


def reference_trimul_core(bundled: torch.Tensor, visibility: torch.Tensor, outgoing: bool = True) -> torch.Tensor:
    """Exact PyTorch reference matching EsmFold2TriangleMultiplicativeUpdate core."""
    D = bundled.shape[-1] // 4
    signal, gate_logits = bundled.split(2 * D, dim=-1)
    routed = signal * torch.sigmoid(gate_logits)
    routed = routed * visibility.unsqueeze(-1).to(routed.dtype)
    left_stream, right_stream = routed.chunk(2, dim=-1)
    if outgoing:
        return torch.einsum("bikd,bjkd->bijd", left_stream, right_stream)
    else:
        return torch.einsum("bkid,bkjd->bijd", left_stream, right_stream)


def make_trimul_inputs(B: int, N: int, D: int, dtype: torch.dtype, device: str = "cuda"):
    torch.manual_seed(42)
    bundled = torch.randn((B, N, N, 4 * D), device=device, dtype=dtype) * 0.25
    visibility = (torch.rand((B, N, N), device=device, dtype=torch.float32) > 0.1).float()
    return bundled, visibility
