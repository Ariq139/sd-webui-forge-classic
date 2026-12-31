"""Adaptive transfer planning preserves capacity and native ownership contracts."""
import unittest

from backend.performance.performance_profile import prefetch_budget_mib
from backend.memory.transfer.prefetch_lookahead_policy import (
    adaptive_distance, active_stream_count, configured_stream_count,
)


class AdaptiveTransferTests(unittest.TestCase):
    def test_large_device_budget_scales_and_host_cap_applies(self):
        gib = 1024**3
        self.assertEqual(prefetch_budget_mib(8*gib), 128)
        self.assertGreater(prefetch_budget_mib(48*gib), 512)
        self.assertLess(prefetch_budget_mib(48*gib, 16*gib), prefetch_budget_mib(48*gib))

    def test_lookahead_uses_remaining_stage_count_not_six(self):
        self.assertEqual(adaptive_distance(40, 4, 2, 4, maximum=20), 10)
        self.assertEqual(adaptive_distance(40, 4, 2, 4, maximum=7), 7)
        self.assertEqual(adaptive_distance(40, 4, 2, 1, maximum=20), 3)
        self.assertEqual(adaptive_distance(40, 4, 2, 4, maximum=2), 2)

    def test_extra_streams_need_hardware_and_timing_evidence(self):
        gib = 1024**3
        self.assertEqual(configured_stream_count(2048, 64*gib), 2)
        self.assertEqual(configured_stream_count(2048, 64*gib, 4), 4)
        self.assertEqual(active_stream_count(4, 12, 4, 2, 2, 3), 2)
        self.assertEqual(active_stream_count(4, 12, 4, 2, 3, 3), 4)
        self.assertEqual(active_stream_count(4, 12, 4, 0, 3, 3), 2)

    def test_byte_budget_allows_more_than_two_completed_contents(self):
        import torch
        from types import SimpleNamespace
        from backend.memory.transfer.staging_buffer_pool import StagingBufferPool
        pool = StagingBufferPool(1024, content_slots=None)
        tags = [SimpleNamespace(source=object()) for _ in range(4)]
        for tag in tags:
            self.assertTrue(pool.offer((torch.zeros(64),), 1024, content=(tag, None)))
        self.assertEqual(len(pool.entries), 4)
        self.assertEqual(pool.bytes, 1024)
        pool.trim(256)
        self.assertEqual(pool.bytes, 256)
        self.assertEqual(len(pool.entries), 1)


if __name__ == "__main__":
    unittest.main()
