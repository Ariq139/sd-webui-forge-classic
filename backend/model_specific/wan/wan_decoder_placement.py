"""Placement-only omissions for the native one-frame Wan decoder."""
import torch


def single_frame_temporal_prefixes(decoder, *, decoder_type, resample_type,
                                   decoder_forward, run_up, resample_forward):
    # WanVAE.decode passes no feature cache for exactly one latent frame.
    # Resample.forward then skips time_conv entirely, using its spatial path.
    if (type(decoder) is not decoder_type
            or getattr(decoder.forward, "__func__", None) is not decoder_forward
            or getattr(decoder.run_up, "__func__", None) is not run_up
            or type(decoder.upsamples) is not torch.nn.Sequential):
        return ()
    prefixes = []
    for index, layer in enumerate(decoder.upsamples):
        if not isinstance(layer, resample_type):
            continue
        if (type(layer) is not resample_type
                or getattr(layer.forward, "__func__", None) is not resample_forward):
            return ()
        if layer.mode == "upsample3d":
            if not isinstance(getattr(layer, "time_conv", None), torch.nn.Conv3d):
                return ()
            prefixes.append(f"decoder.upsamples.{index}.time_conv")
    return tuple(prefixes)


def decoder_scope(root, size_of, temporal_prefixes=()):
    from backend.memory.placement.placement_scope import build_scope
    base = ("encoder", "conv1")
    if temporal_prefixes:
        scope = build_scope(root, base + tuple(temporal_prefixes), size_of)
        if scope:
            return scope
    return build_scope(root, base, size_of)


def scope_sources_on_cpu(root, scope):
    modules = dict(root.named_modules())
    return all(name in modules for name, _ in scope) and all(
        t.device.type == "cpu" for name, _ in scope
        for t in (*modules[name].parameters(), *modules[name].buffers()))
