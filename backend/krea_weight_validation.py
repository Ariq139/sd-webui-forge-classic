"""Sampled weight-only GEMM validation without two separate device waits."""
import torch


def sampled_weight_matches(out, x, qdata, scale, bias):
    n, k = qdata.shape
    flat = x.reshape(-1, k)
    scale = scale.reshape(-1)
    checks = []
    for start in (0, n - 32):
        local = scale if scale.numel() == 1 else scale[start:start + 32]
        reference = torch.nn.functional.linear(flat, qdata[start:start + 32].float()) * local
        if bias is not None:
            reference = reference + bias[start:start + 32]
        checks.append(torch.isclose(out[:, start:start + 32], reference, rtol=3e-3, atol=3e-4).all())
    # Keep the original tolerance and both sampled output regions. Flattening
    # handles scalar and [N, 1] checkpoint scales with the same kernel contract.
    return bool((checks[0] & checks[1]).item())
