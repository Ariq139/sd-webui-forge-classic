"""Experimental public Comfy-Kitchen adapter bypass for audited LoRA factors."""
import math


MIB = 1024**2


def bypass_geometry(rows, width, output_width, rank, element):
    # Keep the fused path in latency-sensitive, low-rank shapes. Large image
    # batches and repeated shared down projections benefit from two GEMMs.
    return (0 < rows <= 512 and 0 < rank <= 32 and width > 0 and output_width > 0
            and rows * output_width * element <= 4 * MIB)


def try_lora_bypass(output, inputs, up, down, scale):
    import torch
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.kitchen_compat import native_abi_enabled, installed_release
    from backend.krea_batch_policy import batch_guard_active
    from backend.prefetch_runtime import current_prefetch_session
    if (not single_gpu_flag("krea_comfy_memory") or batch_guard_active()
            or not native_abi_enabled() or installed_release() == "0.2.40"
            or type(output) is not torch.Tensor or type(inputs) is not torch.Tensor
            or not output.is_cuda or output.dtype not in (torch.bfloat16, torch.float16)
            or inputs.ndim < 2 or output.ndim != inputs.ndim
            or output.shape[:-1] != inputs.shape[:-1]
            or inputs.device != output.device or inputs.dtype != output.dtype
            or not inputs.is_contiguous() or not output.is_contiguous()
            or any(type(t) not in (torch.Tensor, torch.nn.Parameter) or t.ndim != 2
                   or not t.is_floating_point() for t in (up, down))
            or down.shape[1] != inputs.shape[-1] or tuple(up.shape) != (output.shape[-1], down.shape[0])
            or not math.isfinite(scale) or torch.is_grad_enabled()
            or torch.is_autocast_enabled(output.device.type) or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()):
        return None
    if not bypass_geometry(inputs.numel() // inputs.shape[-1], inputs.shape[-1],
                           output.shape[-1], down.shape[0], output.element_size()):
        return None
    session = current_prefetch_session()
    if session is None or getattr(session, "kitchen_bypass_failed", False):
        return None
    from backend.activation_quantization import lora_down_is_shared
    if lora_down_is_shared(inputs, down):
        return None
    from backend.physical_vram import cuda_free_bytes
    need = (output.numel() + up.numel() + down.numel()) * output.element_size()
    if cuda_free_bytes(output.device) < need + 512*MIB:
        return None
    from backend import memory_management as mm
    from backend.sampling.invariant_cache import cached_adapter_cast
    try:
        from comfy_kitchen.adapters import lora_bypass
        from comfy_kitchen import registry
        from comfy_kitchen.exceptions import NoCapableBackendError
    except ImportError:
        return None
    try:
        a = cached_adapter_cast(up, inputs, mm.cast_to_device)
        b = cached_adapter_cast(down, inputs, mm.cast_to_device)
        kwargs = dict(x=inputs, up=a, down=b, scale=float(scale), base=output)
        if registry.get_capable_backend("lora_bypass", kwargs) not in ("triton", "tilelang", "cuda"):
            return None
        from backend.performance import record_region
        with record_region("forge::kitchen_lora_bypass"):
            return lora_bypass(**kwargs)
    except NoCapableBackendError:
        return None
    except torch.cuda.OutOfMemoryError:
        # Public bypass is out-of-place. Retry the ordinary smaller path
        # after unwinding, and do not keep attempting it on this request.
        session.kitchen_bypass_failed = True
    return None
