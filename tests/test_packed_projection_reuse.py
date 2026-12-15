"""Pure Python ownership/accounting tests, without importing PyTorch."""
import unittest

from backend.packed_projection_reuse import PackedProjectionCache


class PackedReuseTests(unittest.TestCase):
    def test_version_and_identity_change(self):
        cache = PackedProjectionCache(limit=64)
        owner = object()
        operands = object()
        self.assertTrue(cache.remember("a", (1,), owner, operands, 16, 64))
        self.assertIs(cache.get("a", (1,)), operands)
        self.assertEqual(cache.bytes, 16)
        self.assertIsNone(cache.get("a", (2,)))
        self.assertEqual(cache.bytes, 0)

    def test_transfer_priority_prevents_rebuild_until_reset(self):
        cache = PackedProjectionCache(limit=64)
        self.assertTrue(cache.remember(1, 1, None, (), 16, 64))
        self.assertFalse(cache.reclaim_for_transfer(17))
        self.assertTrue(cache.reclaim_for_transfer(8))
        self.assertEqual(cache.bytes, 0)
        self.assertFalse(cache.remember(1, 1, None, (), 16, 64))
        cache.reset()
        self.assertTrue(cache.remember(1, 1, None, (), 16, 64))

    def test_limits_and_clear(self):
        cache = PackedProjectionCache(limit=64)
        self.assertFalse(cache.remember(1, 1, None, None, 17, 32))
        self.assertTrue(cache.remember(1, 1, None, None, 16, 32))
        self.assertTrue(cache.remember(2, 2, None, None, 16, 32))
        self.assertFalse(cache.remember(3, 3, None, None, 1, 32))
        self.assertEqual(cache.bytes, 32)
        cache.clear()
        self.assertEqual(cache.bytes, 0)


if __name__ == "__main__":
    unittest.main()
