"""Model replacement ownership helpers (no model or GPU dependencies)."""

from contextlib import contextmanager
from contextvars import ContextVar

_CPU_INITIAL_LOAD = ContextVar("forge_cpu_initial_reload", default=False)
_CACHE_NAMES = ("cached_c", "cached_uc", "cached_hr_c", "cached_hr_uc")


def clear_conditioning_lists(*owners):
    """Invalidate shared lists in place, including already-created requests."""
    seen = set()
    for owner in owners:
        for name in _CACHE_NAMES:
            values = getattr(owner, name, None)
            if type(values) is list and id(values) not in seen:
                seen.add(id(values))
                values[:] = [None] * len(values)


def conditioning_revision(data):
    engine = data.sd_model
    clip = getattr(getattr(engine, "forge_objects", None), "clip", None)
    patcher = getattr(clip, "patcher", None)
    return (data.model_generation, data.forge_hash,
            getattr(patcher, "patches_uuid", None),
            getattr(engine, "current_lora_hash", None))


def retire_engine(data, clear, unload, collect, flush):
    """Offload with the patcher owner still alive; flush after dropping it."""
    # Do not advertise a partially retired engine as a warm hit.
    data.forge_hash = ""
    clear()
    unload()
    data.sd_model = None
    collect()
    flush()


@contextmanager
def cpu_initial_reload():
    token = _CPU_INITIAL_LOAD.set(True)
    try:
        yield
    finally:
        _CPU_INITIAL_LOAD.reset(token)


def cpu_initial_reload_requested():
    return _CPU_INITIAL_LOAD.get()


def load_with_cuda_retry(load, eligible, cleanup, is_cuda_oom):
    """One CPU-initial retry, outside the failed loader's traceback."""
    try:
        return load()
    except Exception as error:
        if not is_cuda_oom(error) or not eligible():
            raise
    cleanup()
    with cpu_initial_reload():
        return load()
