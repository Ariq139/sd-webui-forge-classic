"""Weak registry ownership for model patchers, without CUDA imports."""
import weakref


def _follow_parent(record_ref, ancestors):
    record = record_ref()
    if record is None:
        return
    record._resident_state = None
    for parent_ref in ancestors:
        parent = parent_ref()
        if parent is not None:
            record._set_model(parent)
            return


def bind_patcher(record, model):
    """Track a clone without letting its finalizer keep the record alive."""
    previous = record._patcher_finalizer
    if previous is not None:
        previous.detach()
    record._patcher_finalizer = None
    record._model = weakref.ref(model)
    ancestors = []
    parent = model.parent
    seen = {id(model)}
    while parent is not None and id(parent) not in seen:
        seen.add(id(parent))
        ancestors.append(weakref.ref(parent))
        parent = parent.parent
    if ancestors:
        finalizer = weakref.finalize(model, _follow_parent, weakref.ref(record), tuple(ancestors))
        finalizer.atexit = False
        record._patcher_finalizer = finalizer


def find_loaded_record(records, model):
    """Find the exact live patcher without constructing a temporary record."""
    return next((record for record in records if record.model is model), None)


def shares_parent_pins(patcher):
    """A shallow clone does not own its parent's registration containers."""
    parent = getattr(patcher, "parent", None)
    return (parent is not None
            and getattr(parent, "model", None) is getattr(patcher, "model", None)
            and all(getattr(patcher, name, None) is not None
                    and getattr(patcher, name) is getattr(parent, name, None)
                    for name in ("pinned", "pinned_quantized_sources", "projection_pins")))
