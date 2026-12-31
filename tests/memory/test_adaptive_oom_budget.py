"""CPU-only tests for adaptive CUDA recovery planning and telemetry."""
import gc
import random
import sys
import unittest
import weakref
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import backend
from backend import adaptive_oom_budget as budget

M = budget.MIB
G = 1024*M


class ReserveTests(unittest.TestCase):
    def test_short_text_not_fixed_four_gib(self):
        result = budget.plan_reserve(0, None, 256*M, 1024*M,
            available=7*G, total=8*G, workspace=600*M,
            failure=budget.FailureMemory(128*M, 64*M))
        self.assertEqual(result + 256*M, 1344*M)
        self.assertLess(result + 256*M, 4*G)

    def test_larger_workspace_and_failure_increase_reserve(self):
        common = dict(available=7*G, total=8*G, prior_request=1000*M)
        small = budget.plan_reserve(0, None, 200*M, G, workspace=500*M,
                                    failure=budget.FailureMemory(64*M, 32*M), **common)
        large = budget.plan_reserve(0, None, 200*M, G, workspace=4*G,
                                    failure=budget.FailureMemory(2*G, 32*M), **common)
        self.assertGreater(large, small)
        self.assertGreater(large + 200*M, 4*G)

    def test_placement_failure_not_confused_with_forward_workspace(self):
        common = dict(available=7*G, total=8*G, prior_headroom=5*G)
        forward = budget.plan_reserve(0, None, 0, G,
            failure=budget.FailureMemory(256*M, 128*M, False), **common)
        placement = budget.plan_reserve(0, None, 0, G,
            failure=budget.FailureMemory(256*M, 128*M, True), **common)
        self.assertGreater(forward, placement)
        self.assertEqual(placement, G + 384*M)

    def test_caller_floor_preserved_even_when_impossible(self):
        result = budget.plan_reserve(2*G, 5*G, 256*M, G, available=3*G, total=8*G)
        self.assertEqual(result, 5*G)

    def test_optional_budget_clamped_by_available(self):
        result = budget.plan_reserve(0, None, 256*M, G, available=3*G,
                                     total=8*G, workspace=12*G)
        self.assertEqual(result, 3*G - 256*M)

    def test_overhead_is_not_consumed_by_workspace(self):
        result = budget.plan_reserve(0, None, 500*M, G, workspace=2*G,
                                     total=8*G, retry=False)
        self.assertEqual(result, 2*G + 256*M)

    def test_unknown_failure_still_increases_headroom(self):
        self.assertGreater(budget.plan_reserve(0, None, 0, G, total=8*G), G)

    def test_recent_observation_can_raise_target(self):
        result = budget.plan_reserve(0, None, 0, G, available=7*G, total=8*G,
                                     observed=4*G, retry=False)
        self.assertEqual(result, 5*G + 256*M)

    def test_randomized_reserve_bounds(self):
        rng = random.Random(3060)
        for _ in range(1000):
            memory, minimum, overhead, inference, available, workspace = [rng.randrange(0, 10000)*M for _ in range(6)]
            result = budget.plan_reserve(memory, minimum, overhead, inference,
                                         available=available, total=8*G, workspace=workspace)
            floor = max(memory + overhead, minimum + overhead, inference)
            self.assertGreaterEqual(result + overhead, floor)
            self.assertLessEqual(result + overhead, max(available, floor))


class EvidenceTests(unittest.TestCase):
    def test_parse_allocator_units_and_free(self):
        error = torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.25 GiB. GPU 0 has 8.00 GiB of which 96.50 MiB is free.")
        self.assertEqual(budget.failure_memory(error), budget.FailureMemory(1280*M, int(96.5*M)))
        error._forge_placement_rolled_back = True
        self.assertTrue(budget.failure_memory(error).placement)
        self.assertEqual(budget.failure_memory(RuntimeError("Tried to allocate 128 bytes. 0 bytes is free.")).free, 0)
        self.assertEqual(budget.failure_memory(RuntimeError("unknown")), budget.FailureMemory())

    def test_prompt_batch_and_precision_geometry(self):
        self.assertEqual(budget.prompt_shape(["hi"]), (1, 77))
        self.assertEqual(budget.prompt_shape(["a", "x"*1000]), (2, 1064))
        common = (1, 128, 2560, 9728, 32)
        fp16 = budget.estimate_workspace(*common, 2, 64*M)
        fp32 = budget.estimate_workspace(*common, 4, 128*M)
        self.assertGreater(fp32, fp16)
        self.assertGreater(budget.estimate_workspace(4, 512, 2560, 9728, 32, 2, 64*M, 12), fp16)

    def test_stale_peak_not_reused_as_measurement(self):
        before = budget.MemorySample(G, 8*G, 2*G, 6*G)
        stale = budget.MemorySample(G, 8*G, 2*G + 64*M, 6*G)
        new = budget.MemorySample(G, 8*G, 2*G, 7*G)
        self.assertEqual(budget.observed_growth(before, stale), 64*M)
        self.assertEqual(budget.observed_growth(before, new), 5*G)

    def test_history_weak_bounded_and_revision_scoped(self):
        class Owner:
            pass
        owner = Owner()
        other = Owner()
        history = budget.WorkspaceHistory()
        for value in (10, 3, 2, 1):
            history.remember(owner, "rev1", value)
        self.assertEqual(history.estimate(owner, "rev1"), 3)
        self.assertEqual(history.estimate(owner, "rev2"), 0)
        self.assertEqual(history.estimate(other, "rev1"), 0)
        for i in range(12):
            history.remember(owner, i, i+1)
        self.assertEqual(len(history.owners[owner]), 8)
        ref = weakref.ref(owner)
        del owner
        gc.collect()
        self.assertIsNone(ref())
        self.assertEqual(len(history.owners), 0)

    def test_real_cpu_weight_metadata_and_scope(self):
        root = torch.nn.Module()
        root.config = {"hidden_size": 16, "intermediate_size": 64, "num_attention_heads": 4}
        root.projection = torch.nn.Linear(16, 64, bias=False, dtype=torch.float16)
        root.inactive = torch.nn.Linear(128, 256, bias=False, dtype=torch.float32)
        patcher = NS(model=root, load_device=torch.device("cuda"))
        mm = NS(text_encoder_dtype=lambda device: torch.float16)
        scope = NS(excluded=lambda rows, name: name == "inactive", requested_scope=lambda model: ())
        with patch.dict(sys.modules, {"backend.memory_management": mm, "backend.memory.placement.placement_scope": scope}), \
                patch.object(backend, "memory_management", mm, create=True):
            result = budget._geometry(patcher, text=True, batch=1, tokens=77, outputs=1)
            expected = budget.estimate_workspace(1, 77, 16, 64, 4, 2, 16*64*2)
            self.assertEqual(result, expected)
            scope.excluded = lambda rows, name: False
            self.assertGreater(budget._geometry(patcher, text=True, batch=1, tokens=77, outputs=1), result)
        self.assertEqual(root.projection.weight.dtype, torch.float16)
        self.assertEqual(root.inactive.weight.device.type, "cpu")

    def test_observation_scope_and_success_only(self):
        root = torch.nn.Linear(2, 2)
        patcher = NS(model=root, load_device=torch.device("cuda"), patches_uuid="rev")
        flags = NS(single_gpu_flag=lambda name: True)
        before = budget.MemorySample(3*G, 8*G, 2*G, 2*G)
        after = budget.MemorySample(2*G, 8*G, 2*G, 3*G)
        history = budget.WorkspaceHistory()
        key = ("rev", "test-scope")
        with patch.dict(sys.modules, {"backend.single_gpu_fastpaths": flags}), \
                patch.object(budget, "_load_key", return_value=key), \
                patch.object(budget, "_HISTORY", history), patch.object(budget, "_sample", side_effect=[before, after]):
            with budget.observe_text(patcher, ["a"]):
                budget.record_text_load(patcher, 128*M, None)
            self.assertIsNone(budget._CURRENT.get())
            self.assertEqual(history.estimate(root, key), G)
        with patch.dict(sys.modules, {"backend.single_gpu_fastpaths": flags}), \
                patch.object(budget, "_load_key", return_value=key), \
                patch.object(budget, "_HISTORY", history), patch.object(budget, "_sample", return_value=before):
            with self.assertRaises(ValueError):
                with budget.observe_text(patcher, ["a"]):
                    budget.record_text_load(patcher, 0, None)
                    raise ValueError("failed")
            self.assertIsNone(budget._CURRENT.get())
            self.assertEqual(history.estimate(root, key), G)


class IntegrationBudgetTests(unittest.TestCase):
    def test_single_retry_budget_does_not_ratchet(self):
        owner = object()
        signal = budget.FailureMemory(128*M, 32*M)
        retry = budget.RetryBudget(signal)
        with patch.object(budget, "adaptive_reserve", return_value=2*G) as plan:
            self.assertEqual(retry.text_reserve(owner, 0, None), 2*G)
            self.assertEqual(retry.text_reserve(owner, 2*G, 2*G), 2*G)
            self.assertEqual(retry.text_reserve(owner, 3*G, None), 3*G)
            self.assertEqual(retry.text_reserve(owner, 0, None), 3*G)
            plan.assert_called_once_with(owner, 0, None, text=True, failure=signal)

    def test_retry_target_change_replans(self):
        a, b = object(), object()
        retry = budget.RetryBudget()
        with patch.object(budget, "adaptive_reserve", side_effect=[G, 2*G]) as plan:
            self.assertEqual(retry.text_reserve(a, 0, None), G)
            self.assertEqual(retry.text_reserve(b, 0, None), 2*G)
            self.assertEqual(plan.call_count, 2)

    def test_scope_dtype_and_revision_key(self):
        root = torch.nn.Linear(2, 2)
        owner = NS(model=root, load_device=torch.device("cuda"), patches_uuid="rev")
        state = budget._Observation(owner, ["hi"], 1)
        dtype = torch.float16
        rows = ()
        mm = NS(text_encoder_dtype=lambda device: dtype)
        scope = NS(requested_scope=lambda model: rows)
        with patch.dict(sys.modules, {"backend.memory_management": mm, "backend.memory.placement.placement_scope": scope}), \
                patch.object(backend, "memory_management", mm, create=True):
            original = budget._load_key(state)
            rows = (("unused", 64),)
            changed_scope = budget._load_key(state)
            self.assertNotEqual(original, changed_scope)
            dtype = torch.bfloat16
            changed_dtype = budget._load_key(state)
            self.assertNotEqual(changed_scope, changed_dtype)
            owner.patches_uuid = "new"
            self.assertNotEqual(changed_dtype, budget._load_key(state))

    def test_packed_projection_estimates_dense_materialization_without_cast(self):
        root = torch.nn.Module()
        root.projection = torch.nn.Module()
        layer = root.projection
        layer.weight = torch.nn.Parameter(torch.empty((64, 8), dtype=torch.uint8), requires_grad=False)
        layer.in_features, layer.out_features = 16, 64
        layer.factory_kwargs = {"dtype": torch.float16}
        owner = NS(model=root, load_device=torch.device("cuda"))
        mm = NS(text_encoder_dtype=lambda device: torch.float16)
        scope = NS(excluded=lambda rows, name: False, requested_scope=lambda model: ())
        with patch.dict(sys.modules, {"backend.memory_management": mm, "backend.memory.placement.placement_scope": scope}), \
                patch.object(backend, "memory_management", mm, create=True):
            fp16 = budget._geometry(owner, text=False, batch=1, tokens=77, outputs=1)
            self.assertEqual(fp16, 64*8 + 64*16*2)
            layer.factory_kwargs["dtype"] = torch.float32
            fp32 = budget._geometry(owner, text=False, batch=1, tokens=77, outputs=1)
            self.assertEqual(fp32, 64*8 + 64*16*4)
        self.assertEqual(layer.weight.dtype, torch.uint8)

    def test_adaptive_wrapper_uses_current_capacity_and_failure(self):
        root = torch.nn.Linear(2, 2)
        owner = NS(model=root, load_device=torch.device("cuda"), patches_uuid="rev")
        mm = NS(extra_reserved_memory=lambda: 256*M, minimum_inference_memory=lambda device=None: G,
                logger=NS(info=lambda *args: None))
        sample = budget.MemorySample(3*G, 8*G, 0, 0)
        with patch.dict(sys.modules, {"backend.memory_management": mm}), \
                patch.object(backend, "memory_management", mm, create=True), \
                patch.object(budget, "_geometry", return_value=6*G), \
                patch.object(budget, "_sample", return_value=sample):
            self.assertEqual(budget.adaptive_reserve(owner, text=True,
                failure=budget.FailureMemory(2*G, 0)), 3*G - 256*M)
            self.assertEqual(budget.adaptive_reserve(owner, 4*G, text=True), 4*G)


if __name__ == "__main__":
    unittest.main()
