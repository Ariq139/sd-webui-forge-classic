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


def stage_roots(model, *, include_fixed=False):
    cls = type(model)
    key = (cls.__module__, cls.__name__)
    roots = _ARCHITECTURES.get(key)
    if roots is None or getattr(sys.modules.get(key[0]), key[1], None) is not cls:
        return ()
    if include_fixed and key[0] == "backend.nn.pixeldit.pid":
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
