"""Timing policy tests require only the Python standard library."""
import unittest

from backend.prefetch_lookahead_policy import prefer_deeper, eligible_targets


class LookaheadPolicyTests(unittest.TestCase):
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
