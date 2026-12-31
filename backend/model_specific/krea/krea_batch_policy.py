"""Conservative Krea batching policy for constrained CUDA devices.

Native INT8 layout/dispatch and requested batch geometry stay unchanged.
The reserve is an estimate, not a measured CUDA workspace guarantee.
"""
# Re-export the old helper imports for extensions; state lives in one shared runtime.
from backend.execution.workspace.batch_runtime import (
    BatchWorkspace as BatchWorkspace,
    batch_guard as _shared_batch_guard,
    batch_guard_active as batch_guard_active,
    bounded_batch_active as bounded_batch_active,
    workspace_margin as workspace_margin,
    workspace_allowance as workspace_allowance,
    batch_workspace as batch_workspace,
    batch_workspace_ready as batch_workspace_ready,
    batch_optional_allowance as batch_optional_allowance,
    decline_batch_acceleration as decline_batch_acceleration,
    optional_failed as optional_failed,
    try_readonly_optional as try_readonly_optional,
    try_batch_optional as try_batch_optional,
)
from backend.memory.recovery.allocation_fallback import native_first as native_first

MIB = 1024 ** 2
LIMITED_VRAM = int(8.5 * 1024 ** 3)
_BATCH_FEATURES = ("remaining_experiments", "shared_activation_quantization",
                   "native_int8_mlp_activation", "pack_int8_gate_up",
                   "pack_int8_qkv", "weight_prefetch_mib", "adaptive_prefetch",
                   "reuse_prefetch_buffers", "krea_reference_cache",
                   "resident_denoiser_graph_mib", "adaptive_weight_residency",
                   "cuda_stream", "shared_qkv_output", "experimental_memory_optimizations",
                   "resident_weight_transfers", "krea_fit_packing", "stage_fit_packing", "krea_fit_text_fusion",
                   "krea_txt2img_bounded_swiglu", "krea_txt2img_modulation_cache", "krea_streamed_int8")
# CPU coalescing changes no GPU placement budget. Runtime admission is
# separate and still requires a live workspace and native INT8 operands.
_PLACEMENT_FEATURES = frozenset(("pack_int8_gate_up", "pack_int8_qkv"))
_BOUNDED_FEATURES = _PLACEMENT_FEATURES | frozenset(("shared_activation_quantization", "weight_prefetch_mib"))


def constrained_batch(batch, vram_bytes, *, enabled, explicit_mode=False,
                      available=None, workspace=None, reserve=0):
    if not enabled or explicit_mode or batch <= 1 or vram_bytes <= 0:
        return False
    # Preserve proven small-device protection, not an upper admission limit.
    if vram_bytes <= LIMITED_VRAM:
        return True
    if available is None or workspace is None:
        return False
    from backend.memory.pressure.adaptive_policy import batch_pressure
    return batch_pressure(batch, available, workspace, reserve=reserve)


def extra_activation_bytes(shape, patch, width, mlp_width, element_size, *, text_tokens=1024):
    """Incremental per-block live activation estimate relative to batch one."""
    if (len(shape) not in (4, 5) or shape[0] <= 1 or min(shape) <= 0
            or min(patch, width, mlp_width, element_size) <= 0
            or len(shape) == 5 and shape[2] != 1):
        return 0
    h, w = shape[-2:]
    tokens = ((h + patch - 1) // patch) * ((w + patch - 1) // patch) + text_tokens
    # Residual, normalized input, projection/gate/output and two wide MLP
    # activations. Avoid reserving every transformer block simultaneously.
    return (shape[0] - 1) * tokens * (4 * width + 2 * mlp_width) * element_size


def activation_reserve(base_estimate, minimum, extra):
    return max(base_estimate, minimum + extra) if extra > 0 else base_estimate


def limited_krea_batch(model, shape, device, *, text_tokens=1024, element_size=None, available=None):
    from backend.args import args
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.nn.krea import SingleStreamDiT
    import torch
    if (type(model) is not SingleStreamDiT or device.type != "cuda" or len(shape) not in (4, 5)
            or len(shape) == 5 and shape[2] != 1 or shape[0] <= 1
            or not single_gpu_flag("memory_safeguards")):
        return False
    explicit = any(getattr(args, name, False) for name in ("gpu_only", "highvram", "novram"))
    total = torch.cuda.get_device_properties(device).total_memory
    if explicit or total <= LIMITED_VRAM:
        return constrained_batch(shape[0], total, enabled=True, explicit_mode=explicit)
    from backend import memory_management as mm
    from backend.model_specific.krea.krea_txt2img import live_reserve
    element = element_size or mm.dtype_size(getattr(model, "computation_dtype", torch.float32))
    extra = estimate_extra(model, shape, element, text_tokens=text_tokens)
    working = live_reserve(shape, model.patch, model.first.out_features,
                           model.blocks[0].mlp.gate.out_features, element, text_tokens)
    floor = mm.minimum_inference_memory(device)
    available = mm.get_free_memory(device) if available is None else max(0, available)
    return constrained_batch(shape[0], total, enabled=True, available=available,
                             workspace=max(floor + extra, working + mm.extra_reserved_memory()), reserve=floor)


def estimate_extra(model, shape, element_size, *, text_tokens=1024):
    return extra_activation_bytes(shape, model.patch, model.first.out_features,
                                  model.blocks[0].mlp.gate.out_features, element_size, text_tokens=text_tokens)


def batch_guard(enabled, *, mode="strict"):
    """Apply Krea's existing feature policy using the shared batch runtime."""
    return _shared_batch_guard(enabled, features=_BATCH_FEATURES,
                               placement_features=_PLACEMENT_FEATURES,
                               bounded_features=_BOUNDED_FEATURES, mode=mode)


def conditioning_reserve(prompt, minimum):
    """Short text-only prompts need less than the old fixed 4 GiB reserve."""
    if not isinstance(prompt, (list, tuple)) or not 0 < len(prompt) <= 4:
        return None
    if any(not isinstance(text, str) or len(text) > 4096 for text in prompt):
        return None
    return max(minimum, (1536 + 256 * (len(prompt) - 1)) * MIB)
