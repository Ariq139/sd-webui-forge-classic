"""Timing policy tests require only the Python standard library."""
import unittest

from backend.prefetch_lookahead_policy import (
    adaptive_distance,
    eligible_targets,
    prefer_deeper,
)


class LookaheadPolicyTests(unittest.TestCase):
    def test_adaptive_distance_uses_measured_transfer_to_compute_ratio(self):
        self.assertEqual(adaptive_distance(4.0, 1.0, 0.3, 3), 4)
        self.assertEqual(adaptive_distance(4.2, 1.0, 0.3, 3), 5)
        self.assertEqual(adaptive_distance(20.0, 1.0, 0.3, 3), 6)
        self.assertEqual(adaptive_distance(4.0, 1.0, 0.2, 8), 3)
        self.assertEqual(adaptive_distance(4.0, 1.0, 0.3, 2), 3)
        self.assertEqual(adaptive_distance(float("nan"), 1.0, 1.0, 3), 3)
        self.assertEqual(adaptive_distance(4.0, 1.0, float("nan"), 3), 3)

    def test_exposed_stall_overrides_service_ratio(self):
        self.assertTrue(prefer_deeper(0.3, 1.0, 0.5, 3, False))

    def test_no_wait_samples_preserves_existing_hysteresis(self):
        self.assertFalse(prefer_deeper(0.3, 1.0, 0.0, 0, True))
        self.assertTrue(prefer_deeper(0.95, 1.0, 0.0, 0, False))
        self.assertTrue(prefer_deeper(0.7, 1.0, 0.0, 0, True))
        self.assertFalse(prefer_deeper(0.7, 1.0, 0.0, 0, False))


    def test_offloaded_gap_skips_residents_and_preserves_order(self):
        stages = [False, True, False, False, True, True]
        self.assertEqual(eligible_targets(stages, 1, True, distance=5), (4, 5))
        self.assertEqual(eligible_targets(stages, 1, False, distance=5), (4,))

    def test_boundaries_and_all_resident(self):
        self.assertEqual(eligible_targets([False] * 8, 0, True, distance=6), ())
        self.assertEqual(eligible_targets([False, False, True], 0, True, distance=1), ())
        self.assertEqual(eligible_targets([False, False, True], 0, True, distance=2), (2,))
        self.assertEqual(eligible_targets([True, True], 1, True), ())
        self.assertEqual(eligible_targets([True, True], 0, True, distance=0), ())


if __name__ == "__main__":
    unittest.main()
