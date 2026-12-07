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

    def test_public_id_collision_is_rejected(self):
        cache = ResultCache()
        key = token(1)
        other = public_task(key)[:-1] + "." + "f" * 32 + ".p)"
        self.assertEqual(public_task(other), public_task(key))
        self.assertTrue(cache.begin(key, "txt2img"))
        self.assertFalse(cache.begin(other, "img2img"))
        cache.finish(key, "txt2img", ([], None, "{}", "info", "log"))
        self.assertFalse(cache.begin(other, "txt2img"))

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

    def test_custom_retention_and_duplicate_after_expiry(self):
        from modules.ui_result_recovery import recovery_ttl
        now = [0]
        cache = ResultCache(ttl=30, clock=lambda: now[0])
        key = token(90)
        self.assertTrue(cache.begin(key, "txt2img"))
        now[0] = 100000
        self.assertEqual(cache.status(key, "txt2img"), "pending")
        cache.finish(key, "txt2img", ([], None, "", "", "log"), ttl=recovery_ttl(180))
        now[0] += 1801
        self.assertEqual(cache.status(key, "txt2img"), "ready")
        now[0] += 10800
        self.assertEqual(cache.status(key, "txt2img"), "unknown")
        self.assertFalse(cache.begin(key, "txt2img"))
        self.assertEqual(cache.used, 0)
        self.assertEqual(recovery_ttl(float("nan")), 10800)
        self.assertEqual(recovery_ttl(0), 10800)
        self.assertEqual(recovery_ttl(1440), 86400)

    def test_byte_limit_rejects_large_or_unknown_payload(self):
        cache = ResultCache(budget=4096)
        for i, value in enumerate((Image.new("RGB", (64, 64)), object())):
            key = token(i)
            self.assertTrue(cache.begin(key, "txt2img"))
            cache.finish(key, "txt2img", (value,))
            self.assertEqual(cache.status(key, "txt2img"), "unavailable")
            self.assertEqual(cache.used, 0)

    def test_oversized_gallery_preserves_stats(self):
        cache = ResultCache(budget=4096)
        key = token(4)
        log = "<div class='performance'><p>Time taken: 120 sec.</p><p>VRAM: 7 GB</p></div>"
        self.assertTrue(cache.begin(key, "txt2img"))
        cache.finish(key, "txt2img", ([Image.new("RGB", (128, 128))], None, "{}", "info", log))
        self.assertEqual(cache.status(key, "txt2img"), "partial")
        self.assertIn("120 sec.", cache.get_stats(key, "txt2img"))
        recovered = cache.get(key, "txt2img")
        self.assertEqual(recovered[:4], ({"__type__": "update"},) * 4)
        self.assertIn("7 GB", recovered[-1])
        self.assertEqual(cache.get_stats(key, "img2img"), "")

    def test_saved_image_recovery_and_overwrite_guard(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "image.png")
            image = Image.new("RGB", (128, 128), "blue")
            image.save(path)
            image.already_saved_as = path
            cache = ResultCache(budget=4096)
            key = token(5)
            self.assertTrue(cache.begin(key, "txt2img"))
            cache.finish(key, "txt2img", ({"value": [image]}, None, "{}", "info", "log"))
            self.assertEqual(cache.status(key, "txt2img"), "ready")
            self.assertEqual(cache.get(key, "txt2img")[0]["value"], [path])
            os.unlink(path)
            self.assertEqual(cache.replay(key, "txt2img")[0], "partial")

    def test_stats_survive_gallery_eviction(self):
        cache = ResultCache(limit=1)
        for i in (1, 2):
            self.assertTrue(cache.begin(token(i), "txt2img"))
            cache.finish(token(i), "txt2img", ([], None, "", "", "<div class='performance'>Time taken: 1 sec.</div>"))
        self.assertEqual(cache.status(token(1), "txt2img"), "partial")
        self.assertIn("1 sec.", cache.get_stats(token(1), "txt2img"))
        self.assertFalse(cache.begin(token(1), "txt2img"))

    def test_receipt_preserves_gallery_and_log(self):
        value = ([1, 2], None, "{}", "info", "timing")
        tagged = receipt(value, token(1), "normal")
        self.assertEqual(tagged[:4], value[:4])
        self.assertIn("timing", tagged[-1])
        self.assertIn("normal:" + token(1), tagged[-1])
        self.assertEqual(len(tagged), 5)


if __name__ == "__main__":
    unittest.main()
