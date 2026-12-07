"""Conservative Krea batching policy for constrained CUDA devices.

Native INT8 layout/dispatch and requested batch geometry stay unchanged.
The reserve is an estimate, not a measured CUDA workspace guarantee.
"""
from contextlib import contextmanager
from contextvars import ContextVar

MIB = 1024 ** 2
LIMITED_VRAM = int(8.5 * 1024 ** 3)
_BATCH = ContextVar("forge_krea_batch_guard", default=False)
_BATCH_FEATURES = ("remaining_experiments", "shared_activation_quantization",
                   "native_int8_mlp_activation", "pack_int8_gate_up",
                   "pack_int8_qkv", "weight_prefetch_mib", "adaptive_prefetch",
                   "reuse_prefetch_buffers", "krea_reference_cache",
                   "resident_denoiser_graph_mib", "krea_hot_residency",
                   "cuda_stream")


def constrained_batch(batch, vram_bytes, *, enabled, explicit_mode=False):
    return enabled and not explicit_mode and batch > 1 and 0 < vram_bytes <= LIMITED_VRAM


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


def limited_krea_batch(model, shape, device):
    from backend.args import args
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.nn.krea import SingleStreamDiT
    import torch
    if (type(model) is not SingleStreamDiT or device.type != "cuda" or len(shape) not in (4, 5)
            or len(shape) == 5 and shape[2] != 1 or shape[0] <= 1
            or not single_gpu_flag("memory_safeguards")):
        return False
    # Avoid allocator statistics / driver free-memory queries on every
    # denoiser forward. Device properties are fixed for this process.
    return constrained_batch(shape[0], torch.cuda.get_device_properties(device).total_memory,
                             enabled=True, explicit_mode=any(getattr(args, name, False)
                             for name in ("gpu_only", "highvram", "novram")))


def estimate_extra(model, shape, element_size):
    return extra_activation_bytes(shape, model.patch, model.first.out_features,
                                  model.blocks[0].mlp.gate.out_features, element_size)


def batch_guard_active():
    return _BATCH.get()


@contextmanager
def batch_guard(enabled):
    if not enabled:
        yield
        return
    from backend.performance_profile import suppress_features
    token = _BATCH.set(True)
    try:
        with suppress_features(_BATCH_FEATURES):
            yield
    finally:
        _BATCH.reset(token)


def conditioning_reserve(prompt, minimum):
    """Short text-only prompts need less than the old fixed 4 GiB reserve."""
    if not isinstance(prompt, (list, tuple)) or not 0 < len(prompt) <= 4:
        return None
    if any(not isinstance(text, str) or len(text) > 4096 for text in prompt):
        return None
    return max(minimum, (1536 + 256 * (len(prompt) - 1)) * MIB)


def native_first(run, fallback, is_allocation_oom, cleanup):
    """Use a slow memory fallback only after a real allocation failure."""
    try:
        return run()
    except RuntimeError as error:
        if not is_allocation_oom(error):
            raise
    # The failed native allocation frame is now unwound.
    cleanup()
    return fallback()
