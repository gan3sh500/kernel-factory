"""Production-grade GPU kernel stress-testing utilities.

Covers the 9 verification categories kernel engineers run before shipping to production:
  1. Degenerate & boundary shapes (empty M=0, M=1, prime/unaligned dims)
  2. Large-scale / int32-overflow stress shapes
  3. Non-contiguous, strided, and non-zero storage_offset tensor views
  4. NaN-poisoned out-of-bounds backing buffers (catches off-by-one mask leaks)
  5. Input & grad_output immutability (catches silent in-place mutation bugs)
  6. Extreme numerical values (zeros, constants, tiny subnormals, large values, -0.0)
  7. Bitwise determinism across repeated forward & backward passes
  8. Multi-mode (inference, training, torch.compile fullgraph=True) + multi-shape re-entry
  9. CUDA Graph capture & replay safety (catches hidden CPU syncs)
"""

from __future__ import annotations

from typing import Any, Callable


def make_poisoned_view(tensor: Any, pad_rows: int = 7, pad_cols: int = 13) -> Any:
    """Embed a 2D+ tensor inside a larger NaN-poisoned buffer with non-zero offset & stride.

    Any out-of-bounds load mask bug in a Triton/CUDA kernel reads the surrounding NaNs
    and immediately poisons the output, while simultaneously testing non-contiguous strides
    and non-zero storage_offset().
    """
    import torch

    if tensor.ndim < 2 or tensor.numel() == 0:
        return tensor.clone()
    fill_val = float("nan") if tensor.is_floating_point() else 255
    outer_shape = list(tensor.shape)
    outer_shape[-2] += pad_rows * 2
    outer_shape[-1] += pad_cols * 2
    buf = torch.full(outer_shape, fill_val, device=tensor.device, dtype=tensor.dtype)
    slc = [slice(None)] * (tensor.ndim - 2) + [
        slice(pad_rows, pad_rows + tensor.shape[-2]),
        slice(pad_cols, pad_cols + tensor.shape[-1]),
    ]
    buf[tuple(slc)] = tensor
    view = buf[tuple(slc)]
    assert not view.is_contiguous() or tensor.shape[-2] <= 1
    return view


def make_skewed_moe_counts(num_experts: int, total_tokens: int, pattern: str) -> list[int]:
    """Generate realistic and adversarial token-per-expert counts for MoE stress testing."""
    if num_experts <= 0:
        return []
    if total_tokens == 0 or pattern == "all_empty":
        return [0] * num_experts
    if pattern == "single_hot":
        counts = [0] * num_experts
        counts[num_experts // 2] = total_tokens
        return counts
    if pattern == "last_expert_only":
        counts = [0] * num_experts
        counts[-1] = total_tokens
        return counts
    if pattern == "sparse_interleaved":
        # Half of experts empty, remaining heavily uneven (1, 17, 65, 3, ...)
        counts = [0] * num_experts
        active = [i for i in range(num_experts) if i % 2 == 1] or [0]
        rem = total_tokens
        for idx, e in enumerate(active):
            if idx == len(active) - 1:
                counts[e] = rem
            else:
                take = min(rem, (idx * 17 + 1) % max(2, rem // max(1, len(active) - idx) + 3))
                counts[e] = take
                rem -= take
        return counts
    if pattern == "zipf":
        weights = [1.0 / ((i + 1) ** 1.3) for i in range(num_experts)]
        wsum = sum(weights)
        counts = [int(total_tokens * w / wsum) for w in weights]
        counts[0] += total_tokens - sum(counts)
        return counts
    # Default: uniform
    base, rem = divmod(total_tokens, num_experts)
    return [base + (1 if i < rem else 0) for i in range(num_experts)]


def assert_all_finite(tensor: Any, label: str) -> None:
    import torch

    if tensor.numel() == 0:
        return
    if not torch.isfinite(tensor).all():
        n_nan = int(torch.isnan(tensor).sum().item())
        n_inf = int(torch.isinf(tensor).sum().item())
        raise AssertionError(f"[{label}] Non-finite values detected: {n_nan} NaN, {n_inf} Inf")


def assert_no_mutation(before: list[Any], after: list[Any], names: list[str], label: str) -> None:
    import torch

    for b, a, name in zip(before, after, names):
        if not torch.equal(b, a):
            raise AssertionError(f"[{label}] Input/grad tensor '{name}' was silently mutated in-place!")


def assert_deterministic(fn: Callable[[], Any], label: str) -> None:
    import torch

    out1 = fn()
    out2 = fn()
    if isinstance(out1, tuple):
        for i, (a, b) in enumerate(zip(out1, out2)):
            if not torch.equal(a, b):
                max_d = float((a.float() - b.float()).abs().max().item())
                raise AssertionError(f"[{label}] Non-deterministic output[{i}] (max_diff={max_d})")
    else:
        if not torch.equal(out1, out2):
            max_d = float((out1.float() - out2.float()).abs().max().item())
            raise AssertionError(f"[{label}] Non-deterministic output (max_diff={max_d})")


def assert_cuda_graph_safe(fn: Callable[[], Any], label: str) -> None:
    """Capture and replay fn() inside a CUDA Graph, verifying zero CPU syncs and exact parity."""
    import torch

    if not torch.cuda.is_available():
        return
    # Warmup on a side stream (required by PyTorch CUDA Graph capture)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            ref = fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured_out = fn()
    g.replay()
    torch.cuda.synchronize()

    if isinstance(ref, tuple):
        for i, (a, b) in enumerate(zip(ref, captured_out)):
            if not torch.equal(a, b):
                raise AssertionError(f"[{label}] CUDA Graph replay mismatch on output[{i}]")
    else:
        if not torch.equal(ref, captured_out):
            raise AssertionError(f"[{label}] CUDA Graph replay mismatch")
