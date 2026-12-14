"""Avoid duplicate parameter traversal for ordinary leaf modules."""
import torch


def placement_parameters(module):
    """Return local parameters and whether the legacy scan sees descendants.

    A plain leaf cannot have a different recursive parameter set. Preserve
    the original iterator contract for custom implementations and parents.
    """
    params = dict(module.named_parameters(recurse=False))
    cls = type(module)
    if (not any(child is not None for child in module._modules.values())
            and all(getattr(cls, name, None) is getattr(torch.nn.Module, name)
                    and name not in vars(module)
                    for name in ("named_parameters", "_named_members", "named_modules"))):
        return params, False
    return params, any(name not in params for name, _ in module.named_parameters(recurse=True))


def candidate_parent_names(offloaded_names):
    """Only parents of offloaded projections can form an offloaded group."""
    return {name.rpartition(".")[0] for name in offloaded_names}
