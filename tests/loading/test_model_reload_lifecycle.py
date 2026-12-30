"""CPU regressions for warm model switches and mutable LoRA teardown."""
import gc
import sys
import unittest
import weakref
from types import SimpleNamespace as NS
from unittest.mock import patch

from backend.memory.placement.pipeline_transition import clear_model_transition, drain_auxiliary_transfers
from modules import lora_schedule
from modules.model_management.switching.model_reload_lifecycle import (
    clear_conditioning_lists, conditioning_revision, cpu_initial_reload_requested,
    load_with_cuda_retry, retire_engine,
)


class Engine:
    pass


class AllocationFailure(Exception):
    pass


def is_allocation_failure(error):
    return isinstance(error, AllocationFailure)


class ReloadTests(unittest.TestCase):
    def test_old_owner_lives_until_unload_then_dies_before_flush(self):
        data = NS(sd_model=Engine(), forge_hash="old")
        old = weakref.ref(data.sd_model)
        events = []

        def clear():
            self.assertIsNotNone(old())
            self.assertEqual(data.forge_hash, "")
            events.append("clear")

        def unload():
            self.assertIs(data.sd_model, old())
            events.append("unload")

        def collect():
            gc.collect()
            self.assertIsNone(data.sd_model)
            self.assertIsNone(old())
            events.append("collect")

        retire_engine(data, clear, unload, collect, lambda: events.append("flush"))
        self.assertEqual(events, ["clear", "unload", "collect", "flush"])

    def test_failed_unload_keeps_owner_and_invalidates_hash(self):
        data = NS(sd_model=Engine(), forge_hash="old")
        old = data.sd_model

        def unload():
            raise RuntimeError("offload failed")

        with self.assertRaisesRegex(RuntimeError, "offload failed"):
            retire_engine(data, lambda: None, unload, self.fail, self.fail)
        self.assertIs(data.sd_model, old)
        self.assertEqual(data.forge_hash, "")

    def test_shared_conditioning_lists_invalidated_in_place(self):
        shared = NS(cached_c=["key", object(), {}], cached_uc=["neg", object()])
        request = NS(cached_c=shared.cached_c, cached_hr_c=["hr", object(), {}])
        alias = request.cached_c
        clear_conditioning_lists(shared, request, None)
        self.assertIs(alias, shared.cached_c)
        self.assertEqual(alias, [None] * 3)
        self.assertEqual(shared.cached_uc, [None] * 2)
        self.assertEqual(request.cached_hr_c, [None] * 3)

    def test_revision_tracks_loaded_model_and_adapter(self):
        engine = NS(forge_objects=NS(clip=NS(patcher=NS(patches_uuid="a"))), current_lora_hash="lora-a")
        data = NS(sd_model=engine, model_generation=1, forge_hash="loaded", forge_loading_parameters={"desired": "different"})
        key = conditioning_revision(data)
        data.forge_loading_parameters["desired"] = "another"
        self.assertEqual(conditioning_revision(data), key)
        engine.forge_objects.clip.patcher.patches_uuid = "b"
        self.assertNotEqual(conditioning_revision(data), key)
        engine.forge_objects.clip.patcher.patches_uuid = "a"
        engine.current_lora_hash = "lora-b"
        self.assertNotEqual(conditioning_revision(data), key)
        engine.current_lora_hash = "lora-a"
        data.model_generation += 1
        self.assertNotEqual(conditioning_revision(data), key)

    def test_revision_with_no_clip(self):
        self.assertEqual(conditioning_revision(NS(sd_model=None, model_generation=0, forge_hash="")), (0, "", None, None))

    def test_one_cpu_initial_retry_after_exception_unwinds(self):
        calls = []

        def load():
            calls.append(cpu_initial_reload_requested())
            if len(calls) == 1:
                raise AllocationFailure("CUDA")
            return "replacement"

        def cleanup():
            self.assertIsNone(sys.exc_info()[1])
            self.assertFalse(cpu_initial_reload_requested())
            calls.append("cleanup")

        self.assertEqual(load_with_cuda_retry(load, lambda: True, cleanup, is_allocation_failure), "replacement")
        self.assertEqual(calls, [False, "cleanup", True])
        self.assertFalse(cpu_initial_reload_requested())

    def test_nonallocation_error_not_retried(self):
        def load():
            raise ValueError("bad checkpoint")

        with self.assertRaisesRegex(ValueError, "bad checkpoint"):
            load_with_cuda_retry(load, self.fail, self.fail, is_allocation_failure)

    def test_ineligible_allocation_error_not_retried(self):
        def load():
            raise AllocationFailure()

        with self.assertRaises(AllocationFailure):
            load_with_cuda_retry(load, lambda: False, self.fail, is_allocation_failure)

    def test_second_failure_restores_scope(self):
        calls = []

        def load():
            calls.append(cpu_initial_reload_requested())
            raise AllocationFailure()

        with self.assertRaises(AllocationFailure):
            load_with_cuda_retry(load, lambda: True, lambda: None, is_allocation_failure)
        self.assertEqual(calls, [False, True])
        self.assertFalse(cpu_initial_reload_requested())


class PhaseTests(unittest.TestCase):
    def dependencies(self, *, active=False, borrowed=0, replica_ok=True):
        events = []
        session = NS(ordinary=NS(borrowed_bytes=borrowed), close_ordinary=lambda: events.append("close"))
        def record(name):
            return lambda *a: events.append(name)
        bulk = NS(conditions=NS(clear=record("bulk_conditions")), modulations=NS(clear=record("bulk_modulations")), timing=NS(clear=record("bulk_timing")))
        deps = {
            "backend.memory.transfer.weight_prefetch": NS(prefetch_active=lambda: active),
            "backend.memory.transfer.prefetch_runtime": NS(current_prefetch_session=lambda: session, reset_sampling_prefetch=record("reset"), release_idle_prefetch=record("idle")),
            "backend.memory.residency.resident_denoiser_graph": NS(discard_resident_graph=record("graph")),
            "modules.generation.batch.batch_resources": NS(current_bulk=lambda: bulk, evict_bulk_graph=record("bulk_graph")),
            "backend.sampling.invariant_cache": NS(clear_invariants=record("invariants")),
            "backend.sampling.krea_cache": NS(clear_current_krea_cache=record("krea")),
            "backend.sampling.persistent_invariants": NS(clear_persistent_invariants=record("persistent")),
            "backend.text_processing.krea_text_cache": NS(reclaim_prompt_caches=record("prompt")),
            "backend.model_specific.krea.krea_txt2img_cache": NS(clear_persistent_krea_outputs=record("persistent_krea")),
            "backend.sampling.sampling_function": NS(_discard_parallel_cfg_cache=lambda: replica_ok),
            "backend.nn.krea": NS(clear_krea_position_cache=record("position")),
            "modules.generation.conditioning.lora_schedule": NS(retire_model_bindings=record("lora")),
        }
        engine = NS(clear_raw_conditioning_cache=record("raw"), ref_latents=[object()])
        return deps, session, events, engine

    def test_auxiliary_drains_idle_ordinary_owner(self):
        deps, _, events, _ = self.dependencies()
        with patch.dict(sys.modules, deps):
            self.assertTrue(drain_auxiliary_transfers())
        self.assertEqual(events, ["close"])

    def test_auxiliary_never_drains_borrowed_or_active_owner(self):
        for options in ({"active": True}, {"borrowed": 16}):
            with self.subTest(options=options):
                deps, _, events, _ = self.dependencies(**options)
                with patch.dict(sys.modules, deps):
                    self.assertFalse(drain_auxiliary_transfers())
                self.assertEqual(events, [])

    def test_model_transition_retires_optional_owners_in_order(self):
        deps, _, events, engine = self.dependencies()
        references = engine.ref_latents[:]
        with patch.dict(sys.modules, deps):
            clear_model_transition(engine)
        self.assertEqual(events, ["graph", "bulk_graph", "reset", "idle", "invariants", "krea", "persistent", "persistent_krea", "prompt", "position", "bulk_conditions", "bulk_modulations", "bulk_timing", "lora", "raw"])
        self.assertEqual(engine.ref_latents, references)

    def test_reload_rejects_active_or_borrowed_owner_before_mutation(self):
        for options in ({"active": True}, {"borrowed": 16}):
            with self.subTest(options=options):
                deps, _, events, engine = self.dependencies(**options)
                with patch.dict(sys.modules, deps), self.assertRaises(RuntimeError):
                    clear_model_transition(engine)
                self.assertEqual(events, [])

    def test_replica_failure_stops_replacement(self):
        deps, _, events, engine = self.dependencies(replica_ok=False)
        with patch.dict(sys.modules, deps), self.assertRaisesRegex(RuntimeError, "parallel CFG"):
            clear_model_transition(engine)
        self.assertNotIn("lora", events)
        self.assertNotIn("raw", events)


class AdapterTests(unittest.TestCase):
    def test_retire_only_matching_model_restores_strength_and_keeps_plan(self):
        request = NS(scripts=NS(alwayson_scripts=[]))
        wrapper = NS(patch=[[0.8, None, 1.0, None, None]])
        model = object()
        with lora_schedule.request_scope(request):
            state = lora_schedule._state(request)
            state.planned = True
            state.patcher = NS(model=model)
            state.bindings = [(wrapper, 0.2, ())]
            lora_schedule.retire_model_bindings(NS(forge_objects=NS(unet=NS(model=object()))))
            self.assertEqual(wrapper.patch[0][0], 0.8)
            lora_schedule.retire_model_bindings(NS(forge_objects=NS(unet=NS(model=model))))
            self.assertEqual(wrapper.patch[0][0], 0.2)
            self.assertIsNone(state.patcher)
            self.assertTrue(lora_schedule.blocks_parallel())
        self.assertFalse(lora_schedule.blocks_parallel())

    def test_malformed_wrapper_does_not_skip_other_restorations(self):
        request = NS(scripts=NS(alwayson_scripts=[]))
        valid = NS(patch=[[0.9, None, 1.0, None, None]])
        with self.assertRaises(IndexError):
            with lora_schedule.request_scope(request):
                state = lora_schedule._state(request)
                state.bindings = [(NS(patch=[]), 0.5, ()), (valid, 0.3, ())]
                state.patcher = object()
        self.assertEqual(valid.patch[0][0], 0.3)
        self.assertEqual(state.bindings, [])
        self.assertIsNone(state.patcher)
        self.assertFalse(lora_schedule.blocks_parallel())


if __name__ == "__main__":
    unittest.main()
