"""Demand registration of independent native INT8 CPU weights.

The existing ModelPatcher remains the sole registration owner. No raw
host allocation is released, overwritten or unregistered here.
"""
import torch


def pin_once(attempted, key, register, pinned):
    """Retry at most once per sampling request, including partial success."""
    if pinned():
        return True
    if key not in attempted:
        attempted.add(key)
        register()
    return pinned()


def _state():
    from backend.single_gpu_fastpaths import single_gpu_flag
    if not single_gpu_flag("krea_comfy_memory") or not single_gpu_flag("pin_quantized_weights"):
        return None
    from backend.krea_txt2img import current_text_sampling
    state = current_text_sampling()
    if state is not None and state.immutable():
        return state
    return None


def _storage(module):
    from backend.operations_mixed_precision import is_native_mixed_linear
    from backend.operations_lora import native_weight_only_int8
    from backend.quantized_storage import int8_storage
    if (not is_native_mixed_linear(module) or not native_weight_only_int8(module)
            or module.bias is not None or module.training or module.weight_function
            or module.bias_function or module._forward_hooks or module._forward_pre_hooks
            or getattr(module, "forge_force_cast_weights", False)):
        return None
    storage = int8_storage(module.weight)
    return storage if storage is not None and None not in storage.versions else None


def defer_pin_job(patcher, name, parameter):
    state = _state()
    if (state is None or state.patcher is not patcher or parameter != "weight"
            or not name.startswith("diffusion_model.blocks.") or name + ".weight" in patcher.pinned):
        return False
    from backend.args import args
    if not getattr(args, "weight_prefetch_mib", 0):
        return False
    module = patcher.model.get_submodule(name)
    storage = _storage(module)
    deferred = storage is not None and not all(part.is_pinned() for part in storage.parts)
    if deferred:
        # A projection that misses prefetch/streaming still gets its normal
        # registration before its first ordinary weight transfer.
        module._forge_demand_pin = True
    return deferred


def may_pin_on_demand(module):
    # Cheap rejection before checking free VRAM for an otherwise ineligible
    # pageable source. Full registration/identity checks follow admission.
    return _state() is not None and not torch.cuda.is_current_stream_capturing()


def ensure_demand_pin(module):
    state = _state()
    if state is None or torch.cuda.is_current_stream_capturing():
        return False
    storage = _storage(module)
    if storage is None:
        return False
    from backend import memory_management as mm
    if mm.host_pressure_level():
        return False
    names = getattr(state, "_forge_pin_names", None)
    if names is None:
        names = state._forge_pin_names = {m: "diffusion_model." + n + ".weight"
                                         for n, m in state.model.named_modules()
                                         if n.startswith("blocks.")}
        state._forge_pin_attempts = set()
    key = names.get(module)
    if key is None or state.patcher.model.get_submodule(key.rsplit(".", 1)[0]) is not module:
        return False
    # Never retry an incomplete registration: the patcher still owns any
    # successfully pinned parts and will unregister them at placement time.
    pinned = pin_once(state._forge_pin_attempts, key,
                      lambda: state.patcher.pin_weight_to_device(key),
                      lambda: storage.matches(module.weight) and all(part.is_pinned() for part in storage.parts))
    if pinned:
        module._forge_demand_pin = False
    return pinned
