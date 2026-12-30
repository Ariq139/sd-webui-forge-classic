"""Avoid duplicate parameter traversal for ordinary leaf modules."""
import torch


def placement_parameters(module):
    """Return local parameters and whether the legacy scan sees descendants.

    A plain leaf cannot have a different recursive parameter set. Preserve
    the original iterator contract for custom implementations and parents.
    """
    params = dict(module.named_parameters(recurse=False))
    cls, base, attrs = type(module), torch.nn.Module, vars(module)
    if (not module._modules and cls.named_parameters is base.named_parameters
            and cls._named_members is base._named_members and cls.named_modules is base.named_modules
            and "named_parameters" not in attrs and "_named_members" not in attrs
            and "named_modules" not in attrs):
        return params, False
    return params, any(name not in params for name, _ in module.named_parameters(recurse=True))


def candidate_parent_names(offloaded_names):
    """Only parents of offloaded projections can form an offloaded group."""
    return {name.rpartition(".")[0] for name in offloaded_names}
