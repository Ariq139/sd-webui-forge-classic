"""Reuse schema-only LoRA key maps during one activation, not across models."""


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
