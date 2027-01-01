"""Experimental public Comfy-Kitchen adapter operations for audited factors."""
import math


MIB = 1024**2


def bypass_geometry(rows, width, output_width, rank, element, *, extended=False):
    # Extend only the experimental probe. Rank 64 and larger short-token
    # layouts need real paired benchmarks before becoming the default.
    maximum_rows, maximum_rank, maximum_bytes = (
        (1024, 64, 8 * MIB) if extended else (512, 32, 4 * MIB))
    return (0 < rows <= maximum_rows and 0 < rank <= maximum_rank
            and width > 0 and output_width > 0
            and rows * output_width * element <= maximum_bytes)


def try_lora_bypass(output, inputs, up, down, scale):
    import torch
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.quantization.layouts.kitchen_compat import native_abi_enabled, installed_release
    from backend.execution.workspace.batch_runtime import batch_guard_active
    from backend.memory.transfer.prefetch_runtime import current_prefetch_session
    from backend.kernels.device_capability import cuda_inference_context
    if (not single_gpu_flag("experimental_memory_optimizations") or batch_guard_active()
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
            or not math.isfinite(scale) or not cuda_inference_context(output.device)):
        return None
    if not bypass_geometry(inputs.numel() // inputs.shape[-1], inputs.shape[-1],
                           output.shape[-1], down.shape[0], output.element_size(),
                           extended=single_gpu_flag("remaining_experiments")):
        return None
    session = current_prefetch_session()
    if session is None or getattr(session, "kitchen_bypass_failed", False):
        return None
    from backend.quantization.layouts.activation_quantization import lora_down_is_shared
    if lora_down_is_shared(inputs, down):
        return None
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    need = (output.numel() + up.numel() + down.numel()) * output.element_size()
    if cuda_free_bytes(output.device) < need + 512 * MIB:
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
    except torch.cuda.OutOfMemoryError as error:
        from backend.memory.recovery.memory_errors import is_device_allocation_oom
        if not is_device_allocation_oom(error, output.device):
            raise
        # Public bypass is out-of-place. Retry the ordinary smaller path
        # after unwinding, and do not keep attempting it on this request.
        session.kitchen_bypass_failed = True
    return None


def try_adapter_merge(weight, adapter, strength, computation_dtype):
    """Fuse simple FP32 LoHa/LoKr merges while preserving the base alias."""
    import torch
    from backend.quantization.layouts.kitchen_compat import native_abi_enabled, installed_release
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.execution.workspace.batch_runtime import batch_guard_active
    from modules_forge.packages.comfy.weight_adapter.loha import LoHaAdapter
    from modules_forge.packages.comfy.weight_adapter.lokr import LoKrAdapter
    from backend.kernels.device_capability import cuda_inference_context
    if (not single_gpu_flag("experimental_memory_optimizations") or batch_guard_active()
            or not native_abi_enabled() or installed_release() == "0.2.40"
            or type(weight) is not torch.Tensor or not weight.is_cuda
            or weight.ndim != 2 or not weight.is_contiguous()
            or weight.dtype != torch.float32 or computation_dtype != torch.float32
            or not cuda_inference_context(weight.device)):
        return None
    if type(strength) not in (int, float) or not math.isfinite(strength):
        return None
    if type(adapter) is LoHaAdapter:
        a, b, alpha, c, d, t1, t2, dora = adapter.weights
        if any(t is not None for t in (t1, t2, dora)):
            return None
        factors = (a, b, c, d)
        names = ("w1_up", "w1_down", "w2_up", "w2_down")
        op = "loha_merge"
    elif type(adapter) is LoKrAdapter:
        a, b, alpha, a1, a2, b1, b2, t2, dora = adapter.weights
        if any(t is not None for t in (a1, a2, b1, b2, t2, dora)):
            return None
        factors = (a, b)
        names = ("w1", "w2")
        op = "lokr_merge"
    else:
        return None
    if any(type(t) not in (torch.Tensor, torch.nn.Parameter)
           or t.ndim != 2 or not t.is_floating_point() or not t.is_contiguous()
           or t.requires_grad or t.device.type == "meta" or t.numel() == 0 for t in factors):
        return None
    n, k = weight.shape
    scale = float(strength)
    if op == "loha_merge":
        if any(up.shape[0] != n or down.shape[1] != k
               or up.shape[1] != down.shape[0] or down.shape[0] > 64
               for up, down in ((a, b), (c, d))) or a.shape[1] != c.shape[1]:
            return None
        if alpha is not None:
            if type(alpha) not in (int, float) or not math.isfinite(alpha):
                return None
            scale *= alpha / b.shape[0]
    elif (a.shape[0] * b.shape[0], a.shape[1] * b.shape[1]) != (n, k):
        return None
    if not math.isfinite(scale):
        return None
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    size = weight.numel() * weight.element_size()
    if not 4 * MIB <= size <= 64 * MIB:
        return None
    need = 3 * size + 4 * sum(t.numel() for t in factors)
    if cuda_free_bytes(weight.device) < need + 512 * MIB:
        return None
    try:
        from comfy_kitchen import adapters, registry
        from comfy_kitchen.exceptions import NoCapableBackendError
        merge = getattr(adapters, op, None)
    except ImportError:
        return None
    if merge is None:
        return None
    from backend import memory_management as mm
    try:
        converted = [mm.cast_to_device(t, weight.device, torch.float32) for t in factors]
        kwargs = dict(zip(names, converted))
        kwargs.update(weight=weight, scale=scale)
        if registry.get_capable_backend(op, kwargs) not in ("triton", "tilelang", "cuda"):
            return None
        from backend.performance import record_region
        with record_region("forge::kitchen_" + op):
            result = merge(**kwargs)
    except NoCapableBackendError:
        return None
    except torch.cuda.OutOfMemoryError as error:
        from backend.memory.recovery.memory_errors import is_device_allocation_oom
        if not is_device_allocation_oom(error, weight.device):
            raise
        return None
    # The public merge is out-of-place. Commit only a valid result.
    if (type(result) is not torch.Tensor or result.shape != weight.shape
            or result.dtype != weight.dtype or result.device != weight.device):
        raise RuntimeError("Invalid native adapter merge result")
    weight.copy_(result)
    return weight
