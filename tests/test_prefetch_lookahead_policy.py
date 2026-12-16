"""Timing policy tests require only the Python standard library."""
import unittest

from backend.prefetch_lookahead_policy import prefer_deeper


class LookaheadPolicyTests(unittest.TestCase):
    def test_exposed_stall_overrides_service_ratio(self):
        self.assertTrue(prefer_deeper(0.3, 1.0, 0.5, 3, False))

    def test_no_wait_samples_preserves_existing_hysteresis(self):
        self.assertFalse(prefer_deeper(0.3, 1.0, 0.0, 0, True))
        self.assertTrue(prefer_deeper(0.95, 1.0, 0.0, 0, False))
        self.assertTrue(prefer_deeper(0.7, 1.0, 0.0, 0, True))
        self.assertFalse(prefer_deeper(0.7, 1.0, 0.0, 0, False))


if __name__ == "__main__":
    unittest.main()
