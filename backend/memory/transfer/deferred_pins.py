"""Demand registration of independent native CPU weights.

The existing ModelPatcher remains the sole registration owner. No raw
host allocation is released, overwritten or unregistered here.
"""
from weakref import ref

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
    if not single_gpu_flag("experimental_memory_optimizations") or not single_gpu_flag("pin_quantized_weights"):
        return None
    from backend.model_specific.krea.krea_txt2img import current_text_sampling
    state = current_text_sampling()
    if state is not None and state.immutable():
        return state
    return None


def _storage(module):
    # Use the same versioned native storage contract as resident placement.
    # Unsupported GGUF/custom wrappers and non-leaf consumers stay eager.
    from backend.memory.residency.native_resident_storage import native_linear_leaf, resident_storage
    if not native_linear_leaf(module, generalized=True):
        return None
    return resident_storage(module.weight, generalized=True)


def defer_pin_job(patcher, name, parameter):
    # Called only from an admitted native placement transaction.
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.execution.stages.stage_architectures import ordered_stages, residency_prefixes
    from backend.args import args
    if (parameter != "weight" or name + ".weight" in patcher.pinned
            or not single_gpu_flag("experimental_memory_optimizations")
            or not single_gpu_flag("pin_quantized_weights")
            or not getattr(args, "weight_prefetch_mib", 0)):
        return False
    model = patcher.model.diffusion_model
    krea = type(model).__module__ == "backend.nn.krea"
    if krea:
        state = _state()
        if state is None or state.patcher is not patcher or not name.startswith("diffusion_model.blocks."):
            return False
    elif (not ordered_stages(model, include_fixed=True) or not name.startswith(tuple(
            "diffusion_model." + prefix for prefix in residency_prefixes(model)))):
        return False
    module = patcher.model.get_submodule(name)
    storage = _storage(module)
    deferred = storage is not None and not all(part.is_pinned() for part in storage.parts)
    if deferred:
        # A projection that misses prefetch/streaming still gets its normal
        # registration before its first ordinary weight transfer.
        module._forge_demand_pin = True
        if not krea:
            module._forge_demand_pin_owner = (ref(patcher), patcher.patches_uuid, name + ".weight")
    return deferred


def demand_owner(binding, model, module):
    """Validate the live placement identity before touching registrations."""
    if binding is None:
        return None
    owner, revision, key = binding
    patcher = owner()
    if (patcher is None or patcher.model.diffusion_model is not model
            or patcher.patches_uuid != revision
            or patcher.model.current_weight_patches_uuid != revision
            or patcher.patches or patcher.backup or patcher.weight_wrapper_patches
            or patcher.object_patches or patcher.object_patches_backup
            or patcher.force_cast_weights or patcher.weight_inplace_update):
        return None
    try:
        if patcher.model.get_submodule(key.rsplit(".", 1)[0]) is not module:
            return None
    except AttributeError:
        return None
    return patcher, key


def _generalized_owner(module):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.memory.transfer.prefetch_runtime import current_prefetch_session
    from backend.memory.transfer.weight_prefetch import active_weight_prefetch
    from backend.args import dynamic_args
    if (not single_gpu_flag("experimental_memory_optimizations") or not single_gpu_flag("pin_quantized_weights")
            or dynamic_args.ref_latents or dynamic_args.is_referencing or dynamic_args.context_handler is not None):
        return None
    session = current_prefetch_session()
    active = active_weight_prefetch()
    if session is None or session.owner is None or active is None or not active.keep_native_contents:
        return None
    binding = demand_owner(getattr(module, "_forge_demand_pin_owner", None), session.owner, module)
    return (session, *binding) if binding is not None else None


def may_pin_on_demand(module):
    # Cheap rejection before checking free VRAM for an otherwise ineligible
    # pageable source. Full registration/identity checks follow admission.
    return (getattr(module, "_forge_demand_pin", False)
            and (_state() is not None or _generalized_owner(module) is not None)
            and not torch.cuda.is_current_stream_capturing())


def ensure_demand_pin(module):
    if not getattr(module, "_forge_demand_pin", False):
        return False
    state = _state()
    if torch.cuda.is_current_stream_capturing():
        return False
    general = _generalized_owner(module) if state is None else None
    if state is None and general is None:
        return False
    storage = _storage(module)
    if storage is None:
        return False
    from backend import memory_management as mm
    if mm.host_pressure_level():
        return False
    if general is not None:
        session, patcher, key = general
        # The patcher owns even partially successful registrations.
        # Keep the weak binding so a later request can recover from unpinning.
        return pin_once(session.demand_pin_attempts, (id(patcher), patcher.patches_uuid, key),
                        lambda: patcher.pin_weight_to_device(key),
                        lambda: storage.matches(module.weight) and all(part.is_pinned() for part in storage.parts))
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
    # Keep the demand marker after success. Host-pressure reclamation can
    # unregister the source at a later placement boundary, and the next
    # sampling request must be able to register it again.
    return pin_once(state._forge_pin_attempts, key,
                    lambda: state.patcher.pin_weight_to_device(key),
                    lambda: storage.matches(module.weight) and all(part.is_pinned() for part in storage.parts))
