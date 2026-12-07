import unittest
from PIL import Image
from modules.ui_result_recovery import ResultCache, public_task, receipt


def token(n):
    return f"task({n:032x}.{n+1:032x})"


class RecoveryTests(unittest.TestCase):
    def test_public_id_is_not_recovery_capability(self):
        cache = ResultCache()
        key = token(1)
        self.assertTrue(cache.begin(key, "txt2img"))
        cache.finish(key, "txt2img", ([], None, "{}", "info", "log"))
        self.assertEqual(cache.status(public_task(key), "txt2img"), "unknown")
        self.assertEqual(cache.status(key, "img2img"), "unknown")
        self.assertIsNone(cache.get(token(2), "txt2img"))
        self.assertEqual(cache.get(key, "txt2img")[-1], "log")

    def test_pending_and_duplicate_generation(self):
        cache = ResultCache()
        key = token(1)
        self.assertTrue(cache.begin(key, "txt2img"))
        self.assertFalse(cache.begin(key, "txt2img"))
        self.assertEqual(cache.status(key, "txt2img"), "pending")
        cache.finish(key, "txt2img", ([], None, "", "", "error"))
        self.assertFalse(cache.begin(key, "txt2img"))
        self.assertEqual(cache.get(key, "txt2img")[-1], "error")
        self.assertTrue(cache.begin(token(3), "txt2img"))

    def test_expiry_and_count_limit(self):
        now = [0]
        cache = ResultCache(limit=2, ttl=30, clock=lambda: now[0])
        for i in range(3):
            self.assertTrue(cache.begin(token(i), "txt2img"))
            cache.finish(token(i), "txt2img", (str(i),))
        self.assertIsNone(cache.get(token(0), "txt2img"))
        self.assertEqual(cache.get(token(2), "txt2img"), ("2",))
        now[0] = 31
        self.assertIsNone(cache.get(token(2), "txt2img"))
        self.assertEqual(cache.used, 0)

    def test_byte_limit_rejects_large_or_unknown_payload(self):
        cache = ResultCache(budget=4096)
        for i, value in enumerate((Image.new("RGB", (64, 64)), object())):
            key = token(i)
            self.assertTrue(cache.begin(key, "txt2img"))
            cache.finish(key, "txt2img", (value,))
            self.assertEqual(cache.status(key, "txt2img"), "unavailable")
            self.assertEqual(cache.used, 0)

    def test_receipt_preserves_gallery_and_log(self):
        value = ([1, 2], None, "{}", "info", "timing")
        tagged = receipt(value, token(1), "normal")
        self.assertEqual(tagged[:4], value[:4])
        self.assertIn("timing", tagged[-1])
        self.assertIn("normal:" + token(1), tagged[-1])
        self.assertEqual(len(tagged), 5)


if __name__ == "__main__":
    unittest.main()
