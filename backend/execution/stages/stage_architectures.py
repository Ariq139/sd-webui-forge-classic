"""Exact native denoiser types and their existing execution order.

The registry imports no model modules and never infers support from the
presence of a blocks attribute. Extension subclasses use the ordinary path.
"""
import sys


STAGE_SAFE_OPTIONS = frozenset({
    "cond_or_uncond", "sigmas", "cond_mark", "cond_indices", "uncond_indices",
    "sampling_sigmas", "total_blocks", "block_type", "block_index",
})


# Each tuple is (native class, ordered stage containers). PiD's patch blocks
# remain on the primary GPU in the sharded placement contract.
_ARCHITECTURES = {
    ("backend.nn.krea", "SingleStreamDiT"): ("blocks",),
    ("backend.nn.flux", "IntegratedFluxTransformer2DModel"): ("double_blocks", "single_blocks"),
    ("backend.nn.chroma", "IntegratedChromaTransformer2DModel"): ("double_blocks", "single_blocks"),
    ("backend.nn.lumina", "NextDiT"): ("layers",),
    ("backend.nn.anima", "Anima"): ("blocks",),
    ("backend.nn.qwen", "QwenImageTransformer2DModel"): ("transformer_blocks",),
    ("backend.nn.qwen21", "QwenImage21Transformer2DModel"): ("transformer_blocks",),
    ("backend.nn.moss_image", "MOSSImage"): ("layers",),
    ("backend.nn.wan", "WanModel"): ("blocks",),
    ("backend.nn.unet", "IntegratedUNet2DConditionModel"): ("input_blocks", "middle_block", "output_blocks"),
    ("backend.nn.pixeldit.pid", "PidNet"): ("pixel_blocks",),
}
_LEGACY_PREFETCH = frozenset(("backend.nn.krea", "backend.nn.flux", "backend.nn.lumina", "backend.nn.anima"))


# Feature evidence remains explicit. A model having stages does not prove
# that it supports full-area CFG, invariant replay or parallel batching.
# Keep this alongside the exact-type stage registry, not in each dispatcher.
_EXECUTION_CAPABILITIES = {
    "typed_condition": frozenset(("Anima", "IntegratedFluxTransformer2DModel", "NextDiT")),
    "full_area_image": frozenset(("Anima", "IntegratedFluxTransformer2DModel", "NextDiT")),
    "full_area_single_frame": frozenset(("Anima", "SingleStreamDiT")),
    "parallel_batch": frozenset(("Anima", "SingleStreamDiT", "IntegratedFluxTransformer2DModel",
                                  "IntegratedChromaTransformer2DModel", "IntegratedUNet2DConditionModel",
                                  "MOSSImage", "QwenImageTransformer2DModel", "QwenImage21Transformer2DModel")),
    "invariant_cache": frozenset(("Anima", "IntegratedFluxTransformer2DModel", "SingleStreamDiT", "NextDiT")),
    "invariant_cache_remaining": frozenset(("WanModel", "QwenImage21Transformer2DModel", "IntegratedUNet2DConditionModel")),
    "invariant_cache_experimental": frozenset(("IntegratedChromaTransformer2DModel", "QwenImageTransformer2DModel", "MOSSImage", "PidNet")),
    "specialized_batch_workspace": frozenset(("SingleStreamDiT",)),
    "video_workspace": frozenset(("WanModel",)),
    "fixed_stage_prefix": frozenset(("PidNet",)),
}


def native_architecture_key(model):
    cls = type(model)
    key = cls.__module__, cls.__name__
    if key not in _ARCHITECTURES or getattr(sys.modules.get(key[0]), key[1], None) is not cls:
        return None
    return key


def execution_capability(model, capability):
    key = native_architecture_key(model)
    return key is not None and key[1] in _EXECUTION_CAPABILITIES.get(capability, ())


def stage_roots(model, *, include_fixed=False):
    key = native_architecture_key(model)
    if key is None:
        return ()
    roots = _ARCHITECTURES[key]
    if include_fixed and key[1] in _EXECUTION_CAPABILITIES["fixed_stage_prefix"]:
        return ("patch_blocks", *roots)
    return roots


def ordered_stages(model, *, include_fixed=False):
    result = []
    for root in stage_roots(model, include_fixed=include_fixed):
        container = getattr(model, root, None)
        if container is None:
            return ()
        if root == "middle_block":
            result.append((root, container))
        else:
            result.extend((f"{root}.{index}", block) for index, block in enumerate(container))
    if len({id(block) for _, block in result}) != len(result):
        return ()
    return tuple(result)


def residency_prefixes(model):
    return tuple(root + "." for root in stage_roots(model, include_fixed=True))


def has_legacy_prefetch(model):
    return bool(stage_roots(model)) and type(model).__module__ in _LEGACY_PREFETCH


def speculative_prefetch_safe(model, device):
    """Reject observable model hooks and capture before staging immutable CPU weights."""
    if device.type != "cuda" or not ordered_stages(model, include_fixed=True):
        return False
    from backend.multi_gpu.stage_pipeline import model_hooks_safe
    import torch

    if not model_hooks_safe(model, {}, ()):
        return False
    with torch.cuda.device(device):
        return not torch.cuda.is_current_stream_capturing()
