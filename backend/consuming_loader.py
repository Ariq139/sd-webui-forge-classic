"""Consume an exclusively owned checkpoint dictionary by module subtree.

The normal PyTorch loader copies references into the root and every ancestor
mapping, holding converted source weights until the whole load returns. Use
the same per-module loader contract, but release each completed subtree.
Models with custom public loaders, state-dict hooks or mapping metadata keep
the ordinary path. Only the component loader may opt into consuming ownership.
"""
import torch


def can_consume(model, state):
    return (type(state) is dict
            and getattr(model.load_state_dict, "__func__", None) is torch.nn.Module.load_state_dict
            and all(not m._load_state_dict_pre_hooks and not m._load_state_dict_post_hooks
                    for m in model.modules()))


def consume_state_dict(model, state, *, assign=False, normalize=None, materialize=None,
                       direct_read = None):
    if not can_consume(model, state):
        raise ValueError("Checkpoint is not eligible for destructive loading")
    missing, unexpected, errors = [], [], []

    def load(module, local, prefix):
        metadata = {"assign_to_params_buffers": True} if assign else {}
        if materialize is not None:
            # The standard non-leaf loader reads only its own entries, not
            # child weights. An audited custom leaf can also inspect aliases
            # such as 'scale' and quantization companions.
            standard = type(module)._load_from_state_dict is torch.nn.Module._load_from_state_dict
            own_names = (*module._parameters, *module._buffers, "_extra_state")
            for key in list(local):
                if not standard or key[len(prefix):] in own_names:
                    destination = None
                    if direct_read is not None and standard and not assign:
                        destination = direct_read(module, key[len(prefix):], local[key])
                    local[key] = materialize(local[key]) if destination is None else destination
        if normalize is not None:
            for name in (*module._parameters, *module._buffers):
                key = prefix + name
                if key in local:
                    local[key] = normalize(key, local[key])
        module._load_from_state_dict(local, prefix, metadata, True, missing, unexpected, errors)
        # Partition only after the module's own load, which may inspect or
        # rewrite descendant keys. Preserve the exact child traversal order.
        children = {}
        for key in list(local):
            name, sep, _ = key[len(prefix):].partition(".")
            if sep and module._modules.get(name) is not None:
                children.setdefault(name, {})[key] = local.pop(key)
        local.clear()
        for name, child in module._modules.items():
            if child is not None:
                load(child, children.pop(name, {}), prefix + name + ".")

    load(model, state, "")
    if errors:
        raise RuntimeError("Error(s) in loading state_dict for {}:\n\t{}".format(
            type(model).__name__, "\n\t".join(errors)))
    return missing, unexpected
