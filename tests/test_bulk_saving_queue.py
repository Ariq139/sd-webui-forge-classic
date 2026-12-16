"""Test the bounded PNG queue without importing PyTorch or using CUDA."""
import unittest
from unittest.mock import patch

from modules.bulk_saving import BulkSaver


class Image:
    def __init__(self, width=100, height=100):
        self.width, self.height = width, height
        self.already_saved_as = None

    def copy(self):
        return Image(self.width, self.height)

    def close(self):
        pass


class BulkSavingTests(unittest.TestCase):
    def test_two_pending_images_keep_save_order(self):
        saver = BulkSaver()
        imgs = [Image() for _ in range(3)]
        with patch("modules.bulk_saving._write_png") as write:
            try:
                saver.submit_png(imgs[0], "a.png", None, 90)
                saver.submit_png(imgs[1], "b.png", (("parameters", "seed=2"),), 90)
                self.assertEqual(len(saver.pending), 2)
                self.assertTrue(saver.has_pending("b.png"))
                self.assertIsNone(imgs[0].already_saved_as)
                saver.submit_png(imgs[2], "c.png", None, 90)
                self.assertEqual(imgs[0].already_saved_as, "a.png")
                saver.flush()
                self.assertEqual([v.already_saved_as for v in imgs],
                                 ["a.png", "b.png", "c.png"])
                self.assertEqual(saver.pending_bytes, 0)
                self.assertEqual(write.call_count, 3)
            finally:
                saver.close()

    def test_large_images_share_32_mib_limit(self):
        saver = BulkSaver()
        imgs = [Image(2048, 2048) for _ in range(3)]
        with patch("modules.bulk_saving._write_png"):
            try:
                for i, image in enumerate(imgs):
                    saver.submit_png(image, str(i) + ".png", None, 90)
                self.assertLessEqual(len(saver.pending), 2)
                self.assertLessEqual(saver.pending_bytes, 32 * 1024**2)
                self.assertEqual(imgs[0].already_saved_as, "0.png")
            finally:
                saver.close()


if __name__ == "__main__":
    unittest.main()
