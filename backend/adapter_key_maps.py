"""Reuse schema-only LoRA key maps during one activation, not across models."""
from contextlib import contextmanager
from contextvars import ContextVar


_CURRENT = ContextVar("forge_adapter_key_maps", default=None)


class ActivationKeyMaps:
    def __init__(self):
        self._maps = {}

    def get(self, kind, model, build):
        cached = self._maps.get(kind)
        if cached is not None and cached[0] is model:
            return cached[1]
        value = build(model)
        self._maps[kind] = (model, value)
        return value



@contextmanager
def activation_key_maps():
    maps = ActivationKeyMaps()
    token = _CURRENT.set(maps)
    try:
        yield maps
    finally:
        _CURRENT.reset(token)


def current_key_maps():
    maps = _CURRENT.get()
    return maps if maps is not None else ActivationKeyMaps()
