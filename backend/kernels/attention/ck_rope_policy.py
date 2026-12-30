"""Conservative admission for Comfy-Kitchen's in-place RMSNorm + RoPE.

Native projection q/k views are dead after attention, so reusing their storage
can remove two full-sized allocations per block. This stays experimental until
verified with on-device model and LoRA comparisons.
"""
import torch


def can_inplace_ck_rope(owner, q, k, *source_modules):
    if type(q) is not torch.Tensor or type(k) is not torch.Tensor or not q.is_cuda:
        return False
    from backend.single_gpu_fastpaths import single_gpu_flag
    # Normal non-experimental inference should avoid all metadata work.
    if not single_gpu_flag("remaining_experiments"):
        return False
    if (q.device != k.device
            or q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype
            or q.ndim != 4 or k.ndim != 4
            or q.shape[-1] != k.shape[-1] or q.shape[-1] % 2
            or q.stride(-1) != 1 or k.stride(-1) != 1
            or owner.training or torch.is_grad_enabled()
            or torch.compiler.is_compiling() or torch.is_autocast_enabled(q.device.type)
            or owner._forward_hooks or owner._forward_pre_hooks
            or any(name in vars(owner) for name in ("forward", "_forward", "_call_impl"))):
        return False

    from backend.quantization.layouts.kitchen_compat import installed_release, AUDITED_RELEASES
    if installed_release() not in AUDITED_RELEASES:
        return False
    from backend.quant_ops import ck
    # The eager fallback also exports in-place operations, but should never
    # be mistaken for a new CUDA throughput path.
    if not ck.registry.is_available("cuda"):
        return False
    if torch.cuda.is_current_stream_capturing() or q.data_ptr() == k.data_ptr():
        return False
    from backend.sampling.invariant_cache import cache_dependencies_safe
    return cache_dependencies_safe(*source_modules)
