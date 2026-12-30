"""Tracked regression contracts for native memory owners (CPU/mocked CUDA)."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from backend import adaptive_oom_budget as budget
from backend import transfer_ownership as ownership
from backend.memory.aimdo.safety import AimdoOwnershipError, complete_pending, workspace_admits
from backend.memory.recovery.memory_errors import fatal_cuda_error, is_cuda_allocation_oom
from backend.memory.placement.placement_scope import build_scope
from backend.memory.pressure.physical_vram import sample_cuda_memory
from backend.memory.transfer.storage_identity import root_storage_counts, storage_keys
from backend.memory.residency.native_source_preparation import _candidate
from backend.vae.transfer.vae_stage_prefetch import VAEStageDispatch


class OwnershipTests(unittest.TestCase):
    def setUp(self):
        self.stack = patch.multiple(ownership, _FAILURE=None, _QUARANTINE=[])
        self.stack.start()
        self.addCleanup(self.stack.stop)

    def test_failed_drain_retains_owners_and_blocks_next_transfer(self):
        owner = object()
        event = Mock()
        event.synchronize.side_effect = RuntimeError("device lost")
        with self.assertRaises(ownership.TransferOwnershipError) as caught:
            ownership.synchronize_owned(event, owner, "test drain")
        self.assertTrue(fatal_cuda_error(caught.exception))
        self.assertFalse(is_cuda_allocation_oom(caught.exception))
        self.assertIn((owner, event), ownership._QUARANTINE)
        with self.assertRaises(ownership.TransferOwnershipError):
            ownership.ensure_transfer_healthy()
        event.synchronize.assert_called_once()

    def test_event_record_failure_drains_before_release(self):
        stream = Mock()
        event = Mock()
        event.record.side_effect = ValueError("event failed")
        with patch.object(torch.cuda, "Event", return_value=event):
            with self.assertRaisesRegex(ValueError, "event failed"):
                ownership.record_owned(stream, object(), "test event")
        stream.synchronize.assert_called_once()
        self.assertIsNone(ownership._FAILURE)

    def test_native_unpin_records_retire_once(self):
        first = NS(slot=1, pin_count=1)
        second = NS(slot=2, pin_count=1)
        event1, event2 = Mock(), Mock()
        event1.query.return_value = True
        event2.query.return_value = True
        pending = [(first, event1), (second, event2)]
        unpin = Mock(side_effect=[None, RuntimeError("unpin failed")])
        with self.assertRaises(RuntimeError):
            complete_pending(pending, unpin)
        self.assertEqual(first.pin_count, 0)
        self.assertEqual(second.pin_count, 1)
        self.assertEqual(pending, [(second, event2)])
        self.assertTrue(fatal_cuda_error(AimdoOwnershipError("pin failure")))


class PlacementTests(unittest.TestCase):
    @staticmethod
    def root(aliased):
        root = torch.nn.Module()
        root.active = torch.nn.Module()
        root.inactive = torch.nn.Module()
        original = torch.arange(16.0)
        root.active.register_parameter("weight", torch.nn.Parameter(original[:8], requires_grad=False))
        other = original[8:] if aliased else original[8:].clone()
        root.inactive.register_parameter("weight", torch.nn.Parameter(other, requires_grad=False))
        return root

    @staticmethod
    def size(module):
        return sum(t.numel() * t.element_size() for t in module.parameters())

    def test_distinct_cross_boundary_views_are_rejected(self):
        root = self.root(True)
        self.assertIsNot(root.active.weight, root.inactive.weight)
        self.assertEqual(storage_keys(root.active.weight), storage_keys(root.inactive.weight))
        self.assertFalse(build_scope(root, ("inactive",), self.size))
        self.assertEqual(tuple(root_storage_counts(root).values()), (2,))

    def test_independent_storage_is_eligible(self):
        root = self.root(False)
        self.assertEqual(build_scope(root, ("inactive",), self.size), (("inactive", 32),))

    def test_excluded_ancestor_scalar_has_exclusive_storage(self):
        root = self.root(False)
        scalar = torch.tensor(3.)
        root.register_parameter("scale", torch.nn.Parameter(scalar, requires_grad=False))
        scope = build_scope(root, ("inactive",), self.size, cpu_ancestor_parameters=("scale",))
        self.assertEqual(scope, (("inactive", 32), ("scale", 4)))
        root.inactive.register_buffer("alias", scalar.view(1))
        self.assertFalse(build_scope(root, ("inactive",), self.size, cpu_ancestor_parameters=("scale",)))

    def test_dense_preparation_requires_inference_full_storage(self):
        with torch.inference_mode():
            module = torch.nn.Module()
            module.weight = torch.nn.Parameter(torch.ones(4, 4), requires_grad=False)
            self.assertIsNotNone(_candidate(module, module.weight, "weight"))
            module.bias = torch.nn.Parameter(torch.ones(8)[2:], requires_grad=False)
            self.assertIsNone(_candidate(module, module.bias, "bias"))


class BudgetTests(unittest.TestCase):
    def test_shared_cuda_snapshot_separates_driver_and_allocator_bytes(self):
        stats = {"allocated_bytes.all.current": 100,
                 "allocated_bytes.all.peak": 160,
                 "reserved_bytes.all.current": 200,
                 "active_bytes.all.current": 120}
        with patch.object(torch.cuda, "mem_get_info", return_value=(500, 1000)), \
                patch.object(torch.cuda, "memory_stats", return_value=stats), \
                patch("backend.physical_vram.clamp_physical_free", return_value=400):
            sample = sample_cuda_memory(torch.device("cuda"))
        self.assertEqual((sample.driver_free, sample.physical_free, sample.reusable,
                          sample.available, sample.peak), (500, 400, 80, 480, 160))

    def test_live_workspace_excludes_reclaimable_vbar(self):
        sample = budget.MemorySample(2 * budget.MIB, 8 * budget.MIB, 0, 0, 3 * budget.MIB)
        self.assertEqual(sample.available, 2 * budget.MIB)
        self.assertEqual(sample.capacity, 5 * budget.MIB)

    def test_fault_preserves_remaining_workspace_and_scratch(self):
        self.assertFalse(workspace_admits(2, 3, 0, 0, 0, 2, 1))
        self.assertTrue(workspace_admits(2, 3, 2, 1, 0, 2, 1))
        self.assertFalse(workspace_admits(4, 3, 100, 0, 0, 0, 0))

    def test_original_request_survives_failed_placement(self):
        self.assertEqual(budget.plan_reserve(0, None, 0, 1, prior_request=20,
                                            available=5, failure=budget.FailureMemory(placement=True)), 20)


class StageTests(unittest.TestCase):
    def test_lookahead_preserves_stage_order_and_values(self):
        class Add(torch.nn.Module):
            def __init__(self, value):
                super().__init__()
                self.value = value
            def forward(self, x):
                return x + self.value
        blocks = (Add(1), Add(2), Add(4))
        prefetch = Mock(device=torch.device("cpu"))
        dispatch = VAEStageDispatch(blocks, prefetch, torch.float32)
        x = torch.zeros(1)
        for block in blocks:
            x = dispatch.run(block, x, (), {})
        self.assertEqual(x.item(), 7)
        self.assertEqual([call.args[0] for call in prefetch.stage.call_args_list], list(blocks[1:]))
        self.assertEqual([call.args[0] for call in prefetch.discard.call_args_list], list(blocks))

    def test_unexpected_stage_disables_prefetch(self):
        a, b = torch.nn.Identity(), torch.nn.Identity()
        prefetch = Mock(device=torch.device("cpu"))
        dispatch = VAEStageDispatch((a, b), prefetch, torch.float32)
        x = torch.ones(1)
        self.assertIs(dispatch.run(b, x, (), {}), x)
        self.assertTrue(dispatch.disabled)
        dispatch.close()
        prefetch.close.assert_called_once()
        prefetch.stage.assert_not_called()


if __name__ == "__main__":
    unittest.main()
