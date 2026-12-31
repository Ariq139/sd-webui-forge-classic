"""CPU-only input/geometry regression contracts for the native UI."""
import unittest

from PIL import Image
from modules.generation.img2img_workflow import prepare_input, preview_selection, source_pair
from modules.generation.video_workflow import duration_text, frame_range, frames_for_seconds


class ImageWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.source = Image.new("RGB", (80, 40), "white")

    def test_unpainted_sketch_is_a_valid_input(self):
        image, mask = prepare_input(1, self.source)
        self.assertEqual(image.size, self.source.size)
        self.assertIsNone(mask)

    def test_drawn_mask_and_preview_agree_on_inversion(self):
        drawing = Image.new("RGBA", self.source.size)
        drawing.paste((0, 0, 0, 255), (0, 0, 20, 40))
        image, mask = prepare_input(2, self.source, drawing, invert=True)
        self.assertEqual(mask.getbbox(), (0, 0, 20, 40))
        preview, message = preview_selection(image, mask, invert=True)
        self.assertIn("75.0%", message)
        self.assertEqual(preview.getpixel((0, 0)), (255, 255, 255))
        self.assertLess(preview.getpixel((79, 0))[1], 255)

    def test_missing_empty_and_inverted_empty_masks_fail(self):
        empty = Image.new("RGBA", self.source.size)
        faint = Image.new("RGBA", self.source.size, (0, 0, 0, 32))
        full = Image.new("RGBA", self.source.size, (0, 0, 0, 255))
        for drawing, invert in ((None, False), (empty, False), (empty, True),
                                (faint, True), (full, True)):
            with self.subTest(invert=invert, drawing=drawing), self.assertRaises(ValueError):
                prepare_input(2, self.source, drawing, invert=invert)
        with self.assertRaises(ValueError):
            prepare_input(0, None)

    def test_uploaded_mask_aligns_only_matching_ratio(self):
        mask = Image.new("L", (20, 10))
        mask.paste(255, (0, 0, 10, 10))
        _, result = prepare_input(4, self.source, mask)
        self.assertEqual(result.size, self.source.size)
        self.assertEqual(result.getbbox(), (0, 0, 40, 40))
        with self.assertRaisesRegex(ValueError, "aspect ratios"):
            prepare_input(4, self.source, Image.new("L", (10, 10), 255))

    def test_uploaded_transparency_and_opaque_luminance(self):
        alpha = Image.new("RGBA", self.source.size, (255, 255, 255, 0))
        alpha.paste((0, 0, 0, 255), (0, 0, 20, 40))
        _, result = prepare_input(4, self.source, alpha)
        self.assertEqual(result.getbbox(), (0, 0, 20, 40))
        opaque = Image.new("RGB", self.source.size, "black")
        opaque.paste((255, 255, 255), (0, 0, 20, 40))
        _, result = prepare_input(4, self.source, opaque)
        self.assertEqual(result.getbbox(), (0, 0, 20, 40))

    def test_mask_follows_exif_transform_even_at_equal_size(self):
        source = self.source.copy()
        exif = source.getexif()
        exif[274] = 3
        source.info["exif"] = exif.tobytes()
        drawing = Image.new("RGBA", source.size)
        drawing.paste((0, 0, 0, 255), (0, 0, 20, 40))
        _, mask = prepare_input(2, source, drawing)
        self.assertEqual(mask.getbbox(), (60, 0, 80, 40))

    def test_mode_mapping_is_unchanged(self):
        values = tuple(range(9))
        for mode, expected in enumerate(((0, None), (1, 2), (3, 4), (5, 6), (7, 8))):
            self.assertEqual(source_pair(mode, *values), expected)
        with self.assertRaises(ValueError):
            source_pair(5, *values)


class VideoWorkflowTests(unittest.TestCase):
    def test_shared_frame_ranges_preserve_presets(self):
        self.assertEqual(frame_range("wan", 16), (1, 241, 16))
        self.assertEqual(frame_range("ltx2", 8), (9, 241, 8))
        self.assertIsNone(frame_range("xl", 0))
        self.assertEqual(frame_range("custom_video", 12), (1, 181, 12))

    def test_duration_shortcuts_are_legal_and_clamped(self):
        wan = frame_range("wan", 16)
        ltx = frame_range("ltx2", 8)
        self.assertEqual(frames_for_seconds(5, 16, *wan), 81)
        self.assertEqual(frames_for_seconds(5, 24, *ltx), 121)
        self.assertEqual(frames_for_seconds(10, 60, *ltx), 241)
        self.assertEqual(frames_for_seconds(0.01, 24, *ltx), 9)
        self.assertEqual(frames_for_seconds(100, 16, 1, 240, 16), 225)
        self.assertIn("5.06 s", duration_text(81, 16, *wan))
        self.assertIn("still image", duration_text(1, 16, *wan))

    def test_invalid_inputs_are_rejected(self):
        for rate in (0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                frames_for_seconds(5, rate, 1, 241, 16)
        self.assertIn("supported", duration_text(80, 16, 1, 241, 16))


if __name__ == "__main__":
    unittest.main()
