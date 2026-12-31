"""CPU tests for shared CUDA recovery; no device initialization is required."""
import gc
import sys
import unittest
import weakref
from contextlib import ExitStack, nullcontext
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
import backend
from backend import cuda_oom_recovery as oom


MIB = 1024**2
CUDA = torch.device("cuda", 0)
CPU = torch.device("cpu")


def allocation_error():
    return torch.cuda.OutOfMemoryError("CUDA out of memory")


class RetryTests(unittest.TestCase):
    def test_adaptive_reserve_scope_and_caller_floor(self):
        from backend.memory.recovery.adaptive_oom_budget import FailureMemory
        signal = FailureMemory(128*MIB, 32*MIB)
        target = object()
        with patch("backend.adaptive_oom_budget.adaptive_reserve", return_value=2*1024*MIB) as plan:
            with oom.conservative_placement("text", failure=signal):
                self.assertEqual(oom.conservative_text_reserve(target, 0, None), 2*1024*MIB)
                self.assertEqual(oom.conservative_text_reserve(target, 3*1024*MIB, None), 3*1024*MIB)
                self.assertEqual(oom.conservative_text_reserve(target, 0, None), 3*1024*MIB)
                plan.assert_called_once_with(target, 0, None, text=True, failure=signal)
        self.assertIsNone(oom.conservative_kind())

    def test_retry_runs_outside_failed_frame(self):
        events = []
        def run():
            events.append("run")
            raise allocation_error()
        def cleanup():
            self.assertIsNone(sys.exc_info()[0])
            events.append("cleanup")
        self.assertEqual(oom.retry_once(run, lambda e: True, cleanup, lambda: 7), 7)
        self.assertEqual(events, ["run", "cleanup"])

    def test_success_does_not_call_recovery(self):
        forbidden = Mock(side_effect=AssertionError("unexpected recovery"))
        self.assertEqual(oom.retry_once(lambda: 3, forbidden, forbidden, forbidden), 3)
        forbidden.assert_not_called()

    def test_other_errors_are_not_replayed(self):
        for error in (RuntimeError("CUDA out of memory"), torch.OutOfMemoryError("CPU out of memory"), ValueError("shape")):
            forbidden = Mock(side_effect=AssertionError("unexpected recovery"))
            with self.assertRaises(type(error)) as caught:
                oom.retry_once(Mock(side_effect=error), forbidden, forbidden, forbidden)
            self.assertIs(caught.exception, error)
            forbidden.assert_not_called()

    def test_retry_is_bounded_and_cleanup_failure_aborts(self):
        run = Mock(side_effect=allocation_error())
        retry = Mock(side_effect=allocation_error())
        cleanup = Mock()
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            oom.retry_once(run, lambda e: True, cleanup, retry)
        run.assert_called_once()
        retry.assert_called_once()
        cleanup.assert_called_once()
        retry.reset_mock()
        with self.assertRaisesRegex(ValueError, "drain failed"):
            oom.retry_once(run, lambda e: True, Mock(side_effect=ValueError("drain failed")), retry)
        retry.assert_not_called()

    def test_scope_restoration(self):
        with self.assertRaises(ValueError):
            with oom.conservative_placement("text"):
                self.assertEqual(oom.conservative_kind(), "text")
                with oom.conservative_placement("placement"):
                    self.assertEqual(oom.conservative_kind(), "placement")
                self.assertEqual(oom.conservative_kind(), "text")
                raise ValueError()
        self.assertIsNone(oom.conservative_kind())
        @oom.managed_conditioning
        def run():
            self.assertTrue(oom.conditioning_owns_retry())
            raise ValueError()
        with self.assertRaises(ValueError):
            run()
        self.assertFalse(oom.conditioning_owns_retry())


class FakeRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.dynamic = NS(ref_latents=[], image_slots=None, moss_ref_kv=None,
                          context_handler=None, concat_latent=None, lq_latent=[None, None],
                          is_referencing=False, loading_refiner=False, nunchaku=False,
                          last_extra_generation_params={"previous": "value"})
        self.args = NS(gpu_only=False, highvram=False, deterministic=False)
        self.mm = NS(VRAMState=NS(NORMAL_VRAM=1, LOW_VRAM=2, NO_VRAM=3), vram_state=1,
                     get_torch_device=lambda: CUDA, logger=Mock(), current_loaded_models=[],
                     unload_models_except=Mock(), soft_empty_cache=Mock())
        self.distributed = Mock(return_value=False)
        self.prefetch = Mock(return_value=False)
        self.session = Mock(return_value=None)
        self.scheduled = Mock(return_value=False)
        self.profile = Mock(return_value=True)
        self.clear_transition = Mock()
        self.clear_conditions = Mock()
        self.engine = NS()
        fake_processing = NS(StableDiffusionProcessing=object(), StableDiffusionProcessingTxt2Img=object())
        fake_sd_models = NS(model_data=NS(sd_model=self.engine))
        modules = ModuleType("modules")
        modules.processing = fake_processing
        modules.sd_models = fake_sd_models
        fakes = {"backend.memory_management": self.mm,
                 "backend.args": NS(args=self.args, dynamic_args=self.dynamic),
                 "backend.performance.performance_profile": NS(
                     distributed_execution=self.distributed,
                     denoiser_distribution_requested=self.distributed,
                     execution_component_scope=lambda *args, **kwargs: nullcontext()),
                 "backend.memory.transfer.weight_prefetch": NS(prefetch_active=self.prefetch),
                 "backend.memory.transfer.prefetch_runtime": NS(current_prefetch_session=self.session),
                 "backend.single_gpu_fastpaths": NS(single_gpu_flag=self.profile),
                 "backend.memory.placement.pipeline_transition": NS(clear_model_transition=self.clear_transition),
                 "modules": modules, "modules.processing": fake_processing,
                 "modules.sd_models": fake_sd_models,
                 "modules.generation.conditioning.lora_schedule": NS(blocks_parallel=self.scheduled),
                 "modules.model_management.switching.model_reload_lifecycle": NS(clear_conditioning_lists=self.clear_conditions)}
        self.stack.enter_context(patch.dict(sys.modules, fakes))
        self.stack.enter_context(patch.object(backend, "memory_management", self.mm, create=True))
        self.stack.enter_context(patch.object(torch.cuda, "device", return_value=nullcontext()))
        self.capture = self.stack.enter_context(patch.object(torch.cuda, "is_current_stream_capturing", return_value=False))
        self.stack.enter_context(patch.object(torch.compiler, "is_compiling", return_value=False))

    def test_cleanup_independent_of_optional_profile(self):
        self.profile.return_value = False
        self.args.deterministic = True
        self.mm.vram_state = self.mm.VRAMState.NO_VRAM
        self.assertTrue(oom.cleanup_environment(CUDA))
        self.assertFalse(oom.retry_environment(CUDA))
        self.assertFalse(oom.cleanup_environment(CPU))

    def test_active_owners_and_distributed_execution_decline(self):
        self.assertTrue(oom.retry_environment(CUDA))
        for guard in (self.distributed, self.prefetch, self.scheduled, self.capture):
            guard.return_value = True
            self.assertFalse(oom.cleanup_environment(CUDA))
            guard.return_value = False
        self.session.return_value = NS(ordinary=NS(borrowed_bytes=1))
        self.assertFalse(oom.retry_environment(CUDA))
        self.session.return_value.ordinary.borrowed_bytes = 0
        self.assertTrue(oom.retry_environment(CUDA))
        self.capture.side_effect = RuntimeError("context lost")
        with self.assertRaisesRegex(RuntimeError, "context lost"):
            oom.cleanup_environment(CUDA)

    def test_placement_admission_requires_successful_rollback(self):
        patcher = NS(load_device=CUDA, offload_device=CPU, model=object(),
                     model_patches_models=lambda: [])
        second = NS(load_device=CUDA, offload_device=CPU, model=object(),
                    model_patches_models=lambda: [])
        error = allocation_error()
        with patch.object(oom, "plain_placement", return_value=True):
            self.assertFalse(oom.placement_retry_eligible([patcher], error, strict=False, forced=False))
            error._forge_placement_rolled_back = True
            self.assertTrue(oom.placement_retry_eligible([patcher], error, strict=False, forced=False))
            self.assertFalse(oom.placement_retry_eligible([patcher], error, strict=True, forced=False))
            self.assertFalse(oom.placement_retry_eligible([patcher], error, strict=False, forced=True))
            self.assertFalse(oom.placement_retry_eligible([patcher, patcher], error, strict=False, forced=False))
            self.assertTrue(oom.placement_retry_eligible([patcher, second], error, strict=False, forced=False))
            second.load_device = torch.device("cuda", 1)
            self.assertFalse(oom.placement_retry_eligible([patcher, second], error, strict=False, forced=False))
            with oom.conservative_placement("text"):
                self.assertFalse(oom.placement_retry_eligible([patcher], error, strict=False, forced=False))
            @oom.managed_conditioning
            def managed():
                self.assertFalse(oom.placement_retry_eligible([patcher], error, strict=False, forced=False))
            managed()

    def test_reclaim_keeps_weak_patcher_alive_until_unload(self):
        class Owner:
            pass
        holder = [Owner()]
        ref = weakref.ref(holder[0])
        class Record:
            @property
            def model(self):
                return ref()
        self.mm.current_loaded_models = [Record()]
        events = []
        def clear(engine):
            holder.clear()
            gc.collect()
            self.assertIsNotNone(ref())
            events.append("clear")
        def unload(models, *, device):
            self.assertIsNotNone(ref())
            self.assertEqual(device, CUDA)
            events.append("unload")
        self.clear_transition.side_effect = clear
        self.mm.unload_models_except.side_effect = unload
        self.mm.soft_empty_cache.side_effect = lambda **kwargs: events.append("flush")
        oom.reclaim_cuda(CUDA)
        self.assertEqual(events, ["clear", "unload", "flush"])
        self.clear_conditions.assert_called_once()
        self.assertIsNone(ref())

    def make_engine(self, *, always_fail=False):
        runtime = self
        class Engine:
            def __init__(self):
                self.ini_latent = None
                self.ref_latents = []
                self.forge_objects = NS(clip=NS(patcher=NS(load_device=CUDA, offload_device=CPU)))
                self.calls = []
            @oom.native_text_oom_retry
            def get_learned_conditioning(self, prompt):
                self.calls.append((prompt, oom.conservative_kind(), oom.conditioning_owns_retry(),
                                   dict(runtime.dynamic.last_extra_generation_params)))
                runtime.dynamic.last_extra_generation_params["partial"] = "value"
                if len(self.calls) == 1 or always_fail:
                    raise allocation_error()
                return "conditioning"
        return Engine()

    def test_text_retry_preserves_prompt_and_metadata(self):
        engine = self.make_engine()
        with patch.object(oom, "_native_text_safe", return_value=True), patch.object(oom, "reclaim_cuda") as reclaim:
            self.assertEqual(engine.get_learned_conditioning("unchanged"), "conditioning")
            reclaim.assert_called_once_with(CUDA, engine=engine)
        self.assertEqual(engine.calls, [("unchanged", None, True, {"previous": "value"}),
                                        ("unchanged", "text", True, {"previous": "value"})])
        self.assertFalse(oom.conditioning_owns_retry())
        self.assertIsNone(oom.conservative_kind())

    def test_references_or_unsafe_patches_never_replay_text(self):
        engine = self.make_engine()
        engine.ref_latents = [object()]
        with patch.object(oom, "_native_text_safe", return_value=True), patch.object(oom, "reclaim_cuda") as reclaim:
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                engine.get_learned_conditioning("reference")
            reclaim.assert_not_called()
        self.assertEqual(len(engine.calls), 1)
        engine = self.make_engine()
        with patch.object(oom, "_native_text_safe", return_value=False), patch.object(oom, "reclaim_cuda") as reclaim:
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                engine.get_learned_conditioning("patched")
            reclaim.assert_not_called()
        self.assertEqual(len(engine.calls), 1)

    def test_second_text_failure_is_terminal(self):
        engine = self.make_engine(always_fail=True)
        with patch.object(oom, "_native_text_safe", return_value=True), patch.object(oom, "reclaim_cuda") as reclaim:
            with self.assertRaises(torch.cuda.OutOfMemoryError) as caught:
                engine.get_learned_conditioning("prompt")
            self.assertTrue(caught.exception._forge_oom_cleanup_attempted)
            self.assertEqual(reclaim.call_count, 2)
        self.assertEqual(len(engine.calls), 2)
        self.assertFalse(oom.conditioning_owns_retry())
        self.assertIsNone(oom.conservative_kind())

    def test_failed_generation_is_not_replayed_and_nested_cleanup_once(self):
        calls = []
        error = allocation_error()
        @oom.recover_failed_generation
        def nested():
            calls.append("nested")
            raise error
        @oom.recover_failed_generation
        def outer():
            calls.append("outer")
            return nested()
        with patch.object(oom, "reclaim_cuda") as reclaim:
            with self.assertRaises(torch.cuda.OutOfMemoryError) as caught:
                outer()
            self.assertIs(caught.exception, error)
            reclaim.assert_called_once_with(CUDA, engine=self.engine)
        self.assertEqual(calls, ["outer", "nested"])
        # The common reclamation helper owns cache invalidation; here it
        # was mocked, so the outer job boundary must not duplicate it.
        self.clear_conditions.assert_not_called()
        self.assertFalse(oom._JOB.get())

    def test_cleanup_failure_preserves_original_error(self):
        error = allocation_error()
        @oom.recover_failed_generation
        def run():
            raise error
        with patch.object(oom, "reclaim_cuda", side_effect=ValueError("drain failed")):
            with self.assertRaises(torch.cuda.OutOfMemoryError) as caught:
                run()
        self.assertIs(caught.exception, error)
        self.assertTrue(any("drain failed" in note for note in error.__notes__))
        self.assertFalse(oom._JOB.get())


if __name__ == "__main__":
    unittest.main()
