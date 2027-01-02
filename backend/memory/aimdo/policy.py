"""Admission, priority ordering and memory-accounting policy for AIMDO.

AIMDO is an opt-in backend. These helpers never alter model precision or move
weights; unsupported formats and unsafe execution states simply decline the
mapping and keep Neo's existing ordinary transfer path.
"""
from dataclasses import dataclass

MIB = 1024**2
GIB = 1024**3

QUANTIZED_LAYOUTS = frozenset((
    "TensorWiseINT8Layout",
    "TensorCoreFP8Layout",
    "TensorCoreFP8E4M3Layout",
    "TensorCoreFP8E5M2Layout",
    "TensorCoreAWQW4A16Layout",
    "TensorCoreConvRotW4A4Layout",
    "AsymW4A8Int8Layout",
    "TensorCoreNVFP4Layout",
    "TensorCoreMXFP8Layout",
))


@dataclass(frozen=True)
class MemoryBreakdown:
    """Categories are kept separate so reclaimable bytes are never double-counted."""
    physical_free: int = 0
    allocator_reusable: int = 0
    reclaimable_vbar: int = 0
    usable: int = 0
    virtual_vbar: int = 0

    def as_dict(self):
        return {
            "physical_free": self.physical_free,
            "allocator_reusable": self.allocator_reusable,
            "reclaimable_vbar": self.reclaimable_vbar,
            "usable": self.usable,
            "virtual_vbar": self.virtual_vbar,
        }


def memory_breakdown(device_free, total, *, physical_free, allocator_reusable, reclaimable_vbar, virtual_vbar):
    """Combine driver-free and allocator-reusable bytes with reclaimable VBAR.

    Driver-free memory already excludes resident VBAR pages, while torch
    inactive allocations are not driver-free. Reclaimable VBAR pages are a
    third, disjoint category and are added only to the admission estimate.
    """
    physical_free = max(0, int(physical_free))
    allocator_reusable = max(0, int(allocator_reusable))
    reclaimable_vbar = max(0, int(reclaimable_vbar))
    base = physical_free + allocator_reusable
    usable = base + reclaimable_vbar
    if total is not None:
        usable = min(max(0, int(total)), usable)
    return MemoryBreakdown(physical_free, allocator_reusable, reclaimable_vbar,
                           max(0, int(usable)), max(0, int(virtual_vbar)))


def _version(tensor):
    try:
        version = tensor._version
    except RuntimeError:
        return None
    return version if type(version) is int else None


def _dense_decline(tensor, role):
    import torch
    if type(tensor) not in (torch.Tensor, torch.nn.Parameter):
        return f"{role} is not a dense tensor"
    if tensor.device.type != "cpu":
        return f"{role} is not on CPU"
    if tensor.layout != torch.strided:
        return f"{role} has an unsupported layout"
    if not tensor.is_contiguous():
        return f"{role} is not contiguous"
    if tensor.numel() <= 0:
        return f"{role} is empty"
    try:
        nbytes = tensor.numel() * tensor.element_size()
    except (RuntimeError, TypeError):
        return f"{role} has no addressable storage"
    if nbytes <= 0:
        return f"{role} has no addressable storage"
    if tensor.element_size() <= 0:
        return f"{role} has an unsupported dtype"
    if _version(tensor) is None:
        return f"{role} has no version counter"
    return None


def quantized_decline(source):
    """Return a reason string when a quantized wrapper is not audited for VBAR."""
    import torch
    if type(source).__name__ == "ParameterGGUF":
        from backend.loading.gguf.gguf_stage_storage import gguf_stage_storage
        from backend.operations_gguf import _packed_k_rows
        storage = gguf_stage_storage(source)
        if (storage is None or source.gguf_cls is None
                or source.computation_dtype not in (torch.float16, torch.bfloat16)
                or _packed_k_rows(source) is None):
            return "GGUF packed storage audit declined"
        return None
    if type(source).__name__ != "QuantizedTensor":
        return "not an audited packed tensor"
    layout = getattr(source, "_layout_cls", None)
    if layout not in QUANTIZED_LAYOUTS:
        return f"unsupported quantized layout {layout!r}"
    from backend.quantization.layouts.quantized_storage import packed_storage
    try:
        storage = packed_storage(source)
    except Exception as error:
        return f"quantized layout audit failed: {type(error).__name__}"
    if storage is None:
        return f"packed storage audit declined {layout}"
    if None in getattr(storage, "versions", ()):
        return "packed storage has no version counter"
    for part in getattr(storage, "parts", ()):
        if type(part) is not torch.Tensor:
            return "packed storage part is not a dense tensor"
        if part.device.type != "cpu" or not part.is_contiguous() or part.numel() <= 0:
            return "packed storage part is not a full contiguous CPU tensor"
        if part.layout != torch.strided:
            return "packed storage part has an unsupported layout"
    return None


def bias_decline(bias):
    if type(bias).__name__ == "ParameterGGUF":
        from backend.loading.gguf.gguf_stage_storage import gguf_stage_storage
        if getattr(bias, "gguf_cls", None) is None and gguf_stage_storage(bias) is not None:
            return None
    return _dense_decline(bias, "bias")


def decline_reason(module):
    """Static admission check for one native module owned by ModelPatcher."""
    from backend.operations import native_aimdo_consumer
    if not native_aimdo_consumer(module):
        return "module is not an audited native lease consumer"
    if getattr(module, "parameters_manual_cast", False) is not True:
        return "module is not using manual-cast offload"
    if not hasattr(module, "weight_function") or not hasattr(module, "bias_function"):
        return "module does not use Forge's manual weight path"
    if getattr(module, "weight_function", None) or getattr(module, "bias_function", None):
        return "module has weight or bias callbacks"
    if getattr(module, "weight_scale", None) is not None:
        return "module has a separate FP8 scale path"
    if getattr(module, "forge_force_cast_weights", False):
        return "module is forced to materialize casted weights"
    if getattr(module, "forge_patched_weights", False):
        return "module is currently resident/patched"
    source = getattr(module, "weight", None)
    if source is None:
        return "module has no weight"
    if type(source).__name__ in ("QuantizedTensor", "ParameterGGUF"):
        reason = quantized_decline(source)
        if reason:
            return reason
    else:
        reason = _dense_decline(source, "weight")
        if reason:
            return reason
    bias = getattr(module, "bias", None)
    if bias is not None:
        reason = bias_decline(bias)
        if reason:
            return reason
    return None


def execution_decline(module, device, dtype=None, bias_dtype=None):
    """Per-forward checks for a registered module."""
    import torch
    from backend.device_capability import cuda_inference_context
    if not cuda_inference_context(device):
        return "gradient execution, CUDA graph capture or compilation is active"
    if getattr(module, "training", True):
        return "training mode"
    if torch.is_autocast_enabled("cuda"):
        return "autocast changes the native execution contract"
    if getattr(device, "type", None) != "cuda":
        return "target device is not CUDA"
    reason = decline_reason(module)
    if reason is not None:
        return reason
    # Static admission is rechecked above, including mutable callbacks.
    source = getattr(module, "weight", None)
    if source is None or getattr(source, "device", None) is None or source.device.type != "cpu":
        return "weight source is not on CPU"
    if dtype is not None and dtype != source.dtype:
        return "requested weight dtype requires conversion"
    bias = getattr(module, "bias", None)
    if bias is not None:
        if getattr(bias, "device", None) is None or bias.device.type != "cpu":
            return "bias source is not on CPU"
        if bias_dtype is not None and bias_dtype != bias.dtype:
            return "requested bias dtype requires conversion"
    return None


def graph_capture_declined():
    """VBAR pages cannot be evicted while a captured graph depends on them."""
    import torch
    try:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return True
    except (RuntimeError, AttributeError):
        return True
    try:
        if torch.compiler.is_compiling():
            return True
    except (AttributeError, RuntimeError):
        pass
    return False


def order_modules(modules):
    """Preserve the caller's measured priority order and remove duplicate modules.

    ``ModelPatcher.load`` has already reordered its placement rows by measured
    runtime residency, phase or frequency evidence where available. Lower VBAR
    addresses (and thus higher AIMDO priority) follow the same order here.
    """
    ordered = []
    seen = set()
    for item in modules:
        module = item[1] if isinstance(item, tuple) and len(item) == 2 else item
        ident = id(module)
        if ident in seen:
            continue
        seen.add(ident)
        ordered.append(module)
    return ordered


def supported_quantized_layouts():
    return tuple(sorted(QUANTIZED_LAYOUTS))


def format_mib(value):
    return f"{max(0, int(value)) / MIB:.1f} MiB"
