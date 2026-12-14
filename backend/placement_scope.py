"""Request-scoped placement of an audited subset of a model.

Only explicitly selected native callers may omit weights. The last applied
scope lives on the shared model, not its patcher clones. A new unscoped load
must restore the full model's ordinary placement contract.
"""
from contextlib import contextmanager
from contextvars import ContextVar

_REQUEST = ContextVar("forge_model_placement_scope", default=None)


def applied_scope(root):
    return getattr(root, "_forge_placement_scope", ())


def requested_scope(root):
    request = _REQUEST.get()
    return request[1] if request is not None and request[0] is root else ()


@contextmanager
def placement_scope(root, scope):
    token = _REQUEST.set((root, tuple(scope)))
    try:
        yield
    finally:
        _REQUEST.reset(token)


def excluded(scope, name):
    return any(name == prefix or name.startswith(prefix + ".") for prefix, _ in scope)


def build_scope(root, prefixes, size_of):
    """Reject ambiguous paths, aliases and ancestor-local tensors."""
    prefixes = tuple(prefixes)
    if not prefixes or len(set(prefixes)) != len(prefixes):
        return ()
    modules = dict(root.named_modules(remove_duplicate=False))
    if any(not prefix or prefix not in modules for prefix in prefixes):
        return ()
    if any(a != b and a.startswith(b + ".") for a in prefixes for b in prefixes):
        return ()
    if len({id(module) for module in modules.values()}) != len(modules):
        return ()
    # Do not split a shared parameter or buffer across the boundary.
    owners = {}
    for name, module in modules.items():
        inside = any(name == p or name.startswith(p + ".") for p in prefixes)
        ancestor = any(not name or p.startswith(name + ".") for p in prefixes)
        for tensor in (*module.parameters(recurse=False), *module.buffers(recurse=False)):
            if ancestor or id(tensor) in owners and owners[id(tensor)] != inside:
                return ()
            owners[id(tensor)] = inside
    return tuple((prefix, int(size_of(modules[prefix]))) for prefix in prefixes)


def placement_size(patcher):
    return max(0, patcher.model_size() - sum(size for _, size in applied_scope(patcher.model)))


def move_active_subtrees(root, device, scope, name=""):
    """Whole subtrees retain normal .to behavior; excluded leaves stay put."""
    if excluded(scope, name):
        return
    if not any(not name or prefix.startswith(name + ".") for prefix, _ in scope):
        root.to(device)
        return
    # build_scope guarantees no direct tensors on ancestors.
    for child_name, child in root.named_children():
        move_active_subtrees(child, device, scope, name + "." + child_name if name else child_name)
