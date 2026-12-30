"""Bound temporary dense allocations for standard 2D LoRA merges."""
import torch

_MIB = 1024**2


def merge_tile_rows(rows, columns, compute_bytes, weight_bytes, budget=16 * _MIB):
    # A matmul result, an optional scaled result and a dtype conversion may
    # coexist. Budget all three instead of just the final dense delta.
    return max(1, min(rows, budget // max(1, columns * (2 * compute_bytes + weight_bytes))))


def bounded_lora_add_(weight, up, down, scale, tile_rows):
    """Preserve multiply -> scale -> cast -> add order on each row range.

    Only callers with disposable merge storage and audited plain adapters
    may use this. Never retry after a partial in-place update.
    """
    for start in range(0, weight.shape[0], tile_rows):
        end = min(weight.shape[0], start + tile_rows)
        delta = torch.mm(up[start:end], down)
        if scale != 1.0:
            delta = delta * scale
        weight[start:end].add_(delta.to(weight.dtype))
        del delta
    return weight


def lora_addmm(output, hidden, up, scale):
    flat = output.reshape(-1, output.shape[-1])
    rows = hidden.reshape(-1, hidden.shape[-1])
    return torch.addmm(flat, rows, up.t(), alpha=scale).reshape_as(output)


def try_lora_addmm(output, hidden, up, scale, *, owned_output=False):
    return _try_lora_addmm(output, hidden, up, scale, owned_output=owned_output, addmm=lora_addmm)


def _try_lora_addmm(output, hidden, up, scale, *, owned_output, addmm):
    from backend.single_gpu_fastpaths import single_gpu_flag
    enabled = single_gpu_flag("remaining_experiments")
    if not enabled and output.is_cuda:
        from backend.args import args
        from backend.model_specific.krea.krea_batch_policy import batch_workspace_ready, batch_optional_allowance
        # The broad experimental flag stays suppressed in constrained batches.
        # Admit just the small, out-of-place fused residual under live headroom.
        need = (0 if owned_output else output.numel() * output.element_size()) + 16 * 1024**2
        enabled = (getattr(args, "remaining_experiments", False)
                   and batch_workspace_ready(output.device)
                   and batch_optional_allowance(output.device, need) >= need)
    if (not enabled
            or not all(type(t) in (torch.Tensor, torch.nn.Parameter) for t in (output, hidden, up))
            or not output.is_cuda or output.dtype not in (torch.float16, torch.bfloat16)
            or not all(t.dtype == output.dtype and t.device == output.device and t.is_contiguous()
                       for t in (hidden, up))
            or not output.is_contiguous() or output.ndim < 2 or hidden.ndim != output.ndim
            or up.ndim != 2 or output.shape[:-1] != hidden.shape[:-1]
            or (output.shape[-1], hidden.shape[-1]) != tuple(up.shape)
            or torch.is_grad_enabled() or torch.is_autocast_enabled(output.device.type)
            or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()):
        return None
    # The fused GEMM changes rounding relative to separate scale and addition.
    # Keep the existing activation-space path as the non-experimental baseline.
    if owned_output:
        output.view(-1, output.shape[-1]).addmm_(hidden.reshape(-1, hidden.shape[-1]), up.t(), alpha=scale)
        return output
    return addmm(output, hidden, up, scale)
