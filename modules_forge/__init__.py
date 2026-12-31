"""modules_forge package bootstrap: installs same-object legacy import aliases.

Canonical implementations live in subsystem packages under ``modules_forge.*``.
Legacy ``modules_forge.<flat_module>`` imports resolve to the canonical module
object itself, so shared state, registries and monkey-patched attributes
stay shared with existing extensions. This module stays lightweight and
imports nothing from the application layer.
"""
import importlib
import importlib.abc
import importlib.util
import sys
import threading

ALIASES = {'modules_forge.lora_detection': 'modules_forge.integration.lora_detection', 'modules_forge.native_host_memory': 'modules_forge.native.native_host_memory', 'modules_forge.native_models': 'modules_forge.native.native_models', 'modules_forge.native_outputs': 'modules_forge.native.native_outputs', 'modules_forge.native_pipeline_speed': 'modules_forge.native.native_pipeline_speed', 'modules_forge.native_recipes': 'modules_forge.native.native_recipes', 'modules_forge.native_requests': 'modules_forge.native.native_requests', 'modules_forge.native_runtime': 'modules_forge.native.native_runtime', 'modules_forge.native_validation': 'modules_forge.native.native_validation', 'modules_forge.pruna_decoder': 'modules_forge.native.pruna_decoder'}


class _AliasLoader(importlib.abc.Loader):
    __slots__ = ("canonical", "_module")

    def __init__(self, canonical):
        self.canonical = canonical
        self._module = None

    def create_module(self, spec):
        # Reentrant import of a partially initialized canonical module must
        # fail like a normal circular import instead of registering the
        # legacy name against a module that may never finish executing.
        _bootstrap = getattr(importlib, "_bootstrap", None)
        get_lock = getattr(_bootstrap, "_get_module_lock", None) if _bootstrap else None
        if get_lock is not None:
            lock = get_lock(self.canonical)
            if getattr(lock, "owner", None) == threading.get_ident():
                raise ImportError(
                    f"cannot import name from partially initialized module "
                    f"{self.canonical!r} (most likely due to a circular import)"
                )
        # Resolve the real module before registering the legacy name, as
        # before. Return None so importlib creates a temporary alias module:
        # its initialization must not overwrite the real module's __spec__.
        self._module = importlib.import_module(self.canonical)
        return None

    def exec_module(self, module):
        # importlib returns the final sys.modules entry, not necessarily
        # this temporary module. Keep the canonical metadata and identity.
        sys.modules[module.__spec__.name] = self._module


class _AliasFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._resolving = set()

    def find_spec(self, fullname, path=None, target=None):
        canonical = ALIASES.get(fullname)
        if canonical is None or canonical in self._resolving:
            return None
        self._resolving.add(canonical)
        try:
            spec = importlib.util.find_spec(canonical)
        finally:
            self._resolving.discard(canonical)
        if spec is None:
            return None
        return importlib.util.spec_from_file_location(
            fullname, spec.origin, loader=_AliasLoader(canonical),
            submodule_search_locations=spec.submodule_search_locations)


if not any(isinstance(finder, _AliasFinder) for finder in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())
