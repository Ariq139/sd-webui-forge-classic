"""Modules package bootstrap: installs same-object legacy import aliases.

Canonical implementations live in subsystem packages under ``modules.*``.
Legacy ``modules.<flat_module>`` imports resolve to the canonical module
object itself, so shared state, registries and monkey-patched attributes
stay shared with existing extensions. This module stays lightweight and
imports nothing from the application layer.
"""
import importlib
import importlib.abc
import importlib.util
import sys
import threading

ALIASES = {'modules.batch_gallery': 'modules.generation.batch.batch_gallery', 'modules.batch_planning': 'modules.generation.batch.batch_planning', 'modules.batch_progress': 'modules.generation.batch.batch_progress', 'modules.batch_resources': 'modules.generation.batch.batch_resources', 'modules.bulk_conditioning': 'modules.generation.conditioning.bulk_conditioning', 'modules.bulk_saving': 'modules.generation.outputs.bulk_saving', 'modules.completed_gallery': 'modules.generation.outputs.completed_gallery', 'modules.forge_prompt_metadata': 'modules.generation.conditioning.forge_prompt_metadata', 'modules.gallery_storage': 'modules.generation.outputs.gallery_storage', 'modules.grid_policy': 'modules.generation.batch.grid_policy', 'modules.grouped_inputs': 'modules.generation.batch.grouped_inputs', 'modules.infinite_generation': 'modules.generation.recovery.infinite_generation', 'modules.latent_retention': 'modules.generation.conditioning.latent_retention', 'modules.lora_schedule': 'modules.generation.conditioning.lora_schedule', 'modules.memory_admission': 'modules.runtime.memory.memory_admission', 'modules.mobile_gallery': 'modules.generation.outputs.mobile_gallery', 'modules.model_reload_lifecycle': 'modules.model_management.switching.model_reload_lifecycle', 'modules.preview_delivery': 'modules.generation.outputs.preview_delivery', 'modules.ui_ideogram': 'modules.interface.ui_ideogram', 'modules.ui_ltx2_video': 'modules.interface.ui_ltx2_video', 'modules.ui_neo_guide': 'modules.interface.ui_neo_guide', 'modules.ui_result_recovery': 'modules.interface.ui_result_recovery', 'modules.ui_result_utils': 'modules.interface.ui_result_utils', 'modules.ui_workspace': 'modules.interface.ui_workspace', 'modules.video_stream': 'modules.video.video_stream'}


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
