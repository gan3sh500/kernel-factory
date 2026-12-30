import torch

# Exact GPT-OSS / transformers MXFP4 E2M1 lookup table
FP4_VALUES = [
    +0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def dequantize_mxfp4_reference(
    w_blocks: torch.Tensor,
    w_scales: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """
    Exact PyTorch reference matching transformers/integrations/mxfp4.py:
      w_blocks: (E, N, K // 2) uint8
      w_scales: (E, N, K // 32) uint8 (E8M0, bias 127)
    Returns:
      w_dequant: (E, N, K) in `dtype`
    """
    E, N, K_half = w_blocks.shape
    K = K_half * 2
    lut = torch.tensor(FP4_VALUES, dtype=torch.float32, device=w_blocks.device)
    blk = w_blocks.to(torch.uint8)
    lo = lut[(blk & 0x0F).to(torch.long)]
    hi = lut[(blk >> 4).to(torch.long)]
    w = torch.empty((E, N, K), dtype=torch.float32, device=w_blocks.device)
    w[..., 0::2] = lo
    w[..., 1::2] = hi
    exp = w_scales.to(torch.int32) - 127
    # Broadcast each scale over its 32-element block
    w = torch.ldexp(w.view(E, N, K // 32, 32), exp.unsqueeze(-1)).view(E, N, K)
    return w.to(dtype)


def reference_mxfp4_moe(
    x: torch.Tensor,
    w_blocks: torch.Tensor,
    w_scales: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """
    Eager PyTorch reference: upcasts MXFP4 weights to x.dtype (4x VRAM) and loops over experts.
    """
    w = dequantize_mxfp4_reference(w_blocks, w_scales, dtype=x.dtype)
    out = torch.empty((x.shape[0], w.shape[1]), device=x.device, dtype=x.dtype)
    start = 0
    for e, end in enumerate(offs.tolist()):
        if end > start:
            out[start:end] = x[start:end] @ w[e].t()
        start = end
    return out


def make_mxfp4_inputs(E: int, S: int, N: int, K: int, dtype: torch.dtype, device: str = "cuda"):
    torch.manual_seed(42)
    x = torch.randn((S, K), device=device, dtype=dtype) * 0.5
    w_blocks = torch.randint(0, 256, (E, N, K // 2), device=device, dtype=torch.uint8)
    # Realistic E8M0 exponents around 2^-6 .. 2^-2 (121..125) to keep outputs well-scaled
    w_scales = torch.randint(121, 126, (E, N, K // 32), device=device, dtype=torch.uint8)
    # Distribute S tokens across E experts (including some variable counts)
    counts = torch.full((E,), S // E, device=device, dtype=torch.int32)
    counts[: S % E] += 1
    offs = torch.cumsum(counts, dim=0).to(torch.int32)
    return x, w_blocks, w_scales, offs
