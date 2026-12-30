"""Request-scoped placement of an audited subset of a model.

Only explicitly selected native callers may omit weights. The last applied
scope lives on the shared model, not its patcher clones. A new unscoped load
must restore the full model's ordinary placement contract.
"""
from collections import Counter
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


def build_scope(root, prefixes, size_of, *, cpu_ancestor_parameters=(), storage_parts=None):
    """Reject ambiguous paths, aliases and ancestor-local tensors."""
    prefixes = tuple(prefixes)
    direct = tuple(cpu_ancestor_parameters)
    if len(set(direct)) != len(direct):
        return ()
    if not prefixes or len(set(prefixes)) != len(prefixes):
        return ()
    modules = dict(root.named_modules(remove_duplicate=False))
    if any(not prefix or prefix not in modules for prefix in prefixes):
        return ()
    if any(a != b and a.startswith(b + ".") for a in prefixes for b in prefixes):
        return ()
    if len({id(module) for module in modules.values()}) != len(modules):
        return ()
    # Explicitly excluded, unused CPU scalar parameters on scope ancestors
    # may remain on CPU too. All other ancestor-local tensors still decline.
    from backend.memory.transfer.storage_identity import storage_keys, storage_parts as native_parts
    def resolve(value):
        parts = native_parts(value)
        return parts if parts is not None or storage_parts is None else storage_parts(value)

    direct_sizes, direct_keys = {}, set()
    owners, backing_owners = {}, {}
    backing_counts = Counter()
    for name, module in modules.items():
        inside = any(name == p or name.startswith(p + ".") for p in prefixes)
        ancestor = any(not name or p.startswith(name + ".") for p in prefixes)
        for local, tensor in (*module.named_parameters(recurse=False, remove_duplicate=False),
                              *module.named_buffers(recurse=False, remove_duplicate=False)):
            path = f"{name}.{local}" if name else local
            direct_inside = path in direct
            if direct_inside:
                import torch
                if (not ancestor or inside or type(tensor) is not torch.nn.Parameter
                        or tensor.device.type != "cpu" or tensor.ndim != 0 or tensor.grad is not None
                        or tensor.layout != torch.strided or tensor.storage_offset() != 0
                        or tensor.untyped_storage().nbytes() != tensor.element_size()):
                    return ()
                direct_sizes[path] = tensor.element_size()
            elif ancestor:
                return ()
            owned = inside or direct_inside
            if id(tensor) in owners and owners[id(tensor)] != owned:
                return ()
            owners[id(tensor)] = owned
            keys = storage_keys(tensor, resolver=resolve)
            # Unknown backing ownership cannot prove a split safe.
            if keys is None:
                return ()
            if direct:
                backing_counts.update(keys)
                if direct_inside:
                    direct_keys.update(keys)
            for key in keys:
                if key in backing_owners and backing_owners[key] != owned:
                    return ()
                backing_owners[key] = owned
    # The ancestor-scalar exception requires exclusive backing storage,
    # even if another alias would also remain outside the active scope.
    if set(direct_sizes) != set(direct) or any(backing_counts[key] != 1 for key in direct_keys):
        return ()
    return (tuple((prefix, int(size_of(modules[prefix]))) for prefix in prefixes)
            + tuple((name, direct_sizes[name]) for name in direct))


def placement_size(patcher):
    return max(0, patcher.model_size() - sum(size for _, size in applied_scope(patcher.model)))


def move_active_subtrees(root, device, scope, name=""):
    """Whole subtrees retain normal .to behavior; excluded leaves stay put."""
    if excluded(scope, name):
        return
    if not any(not name or prefix.startswith(name + ".") for prefix, _ in scope):
        root.to(device)
        return
    # build_scope guarantees no active direct tensors on ancestors.
    for child_name, child in root.named_children():
        move_active_subtrees(child, device, scope, name + "." + child_name if name else child_name)
