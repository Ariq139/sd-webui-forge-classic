"""Low-overhead profiler annotations used by Forge hot paths."""

from contextlib import contextmanager, nullcontext
from threading import local
from weakref import ref

# Import torch only in enabled profiler paths. The hardware-policy submodule
# is imported by backend.args before allocator and AIMDO initialization.
_state = local()


def profiler_enabled() -> bool:
    return bool(getattr(_state, "enabled", False))


def set_profiler_enabled(enabled: bool) -> None:
    _state.enabled = bool(enabled)
    if not enabled:
        _state.profile_model = None
        _state.module_names = {}


def record_region(name: str):
    """Create a profiler range only while Forge's profiler is collecting."""
    if not profiler_enabled():
        return nullcontext()
    import torch
    return torch.profiler.record_function(name)


def register_profile_model(model):
    """Identify actual denoiser call sites without retaining a model or its weights."""
    if not profiler_enabled():
        return
    owner = getattr(_state, "profile_model", None)
    if owner is not None and owner() is model:
        return
    _state.profile_model = ref(model)
    _state.module_names = {id(module): name or type(model).__name__ for name, module in model.named_modules()}
    from backend.memory.residency.residency_policy import model_signature
    try:
        signature = model_signature(model)
    except (ValueError, TypeError, RuntimeError, AttributeError):
        return
    import torch
    with torch.profiler.record_function("forge::residency_model::" + signature):
        pass


@contextmanager
def _named_region(name, module, part):
    import torch
    label = getattr(_state, "module_names", {}).get(id(module), type(module).__name__)
    # Retain the original aggregate range as well as per-module evidence.
    with torch.profiler.record_function(name), torch.profiler.record_function(f"{name}::{label}::{part}"):
        yield


def record_module_region(name, module, part):
    if not profiler_enabled():
        return nullcontext()
    return _named_region(name, module, part)
