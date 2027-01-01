"""Focused video geometry and endpoint-routing contracts, independent of CUDA."""
import unittest
from types import SimpleNamespace
from modules.generation.video_workflow import (
    IMAGE_TO_VIDEO, TEXT_TO_VIDEO, align_video_frames, frames_from_duration,
    select_video_inputs, validate_video_frames, video_duration, video_fps,
    legacy_video_controls, image_tab_batch_size,
)


class DedicatedVideoTests(unittest.TestCase):
    def test_image_tabs_only_offer_legacy_video_on_request(self):
        for arch in ("wan", "ltx2"):
            self.assertFalse(legacy_video_controls(arch, SimpleNamespace()))
            self.assertTrue(legacy_video_controls(arch, SimpleNamespace(forge_legacy_video_controls=True)))
            self.assertTrue(legacy_video_controls(arch, SimpleNamespace(hidden_tabs=["Video"])))
        for arch in ("moss", "xl", "anima", "ideogram", "custom_image"):
            self.assertFalse(legacy_video_controls(arch, SimpleNamespace(forge_legacy_video_controls=True)))
        self.assertEqual(image_tab_batch_size("wan", SimpleNamespace(), 81), 1)
        self.assertEqual(image_tab_batch_size("wan", SimpleNamespace(forge_legacy_video_controls=True), 81), 81)
        self.assertEqual(image_tab_batch_size("wan", SimpleNamespace(hidden_tabs=["Video"]), 81), 81)
        self.assertEqual(image_tab_batch_size("moss", SimpleNamespace(), 2), 2)
        self.assertEqual(image_tab_batch_size("ltx2", SimpleNamespace(), 121), 121)

    def test_arbitrary_duration_and_no_legacy_maximum(self):
        self.assertEqual(frames_from_duration("wan", 22.5, 16), 361)
        self.assertEqual(frames_from_duration("ltx2", 40, 24), 961)
        self.assertEqual(video_duration("wan", 361, 16), 361 / 16)
        self.assertEqual(frames_from_duration("wan", 2.25, 24), 53)

    def test_round_trip_and_minimum_geometry(self):
        for arch, minimum, step in (("wan", 5, 4), ("ltx2", 9, 8)):
            self.assertEqual(align_video_frames(arch, 1), minimum)
            for fps in (1, 16, 24, 60):
                for frames in (minimum, minimum + step, minimum + step*1000):
                    self.assertEqual(frames_from_duration(arch, video_duration(arch, frames, fps), fps), frames)

    def test_invalid_values(self):
        for value in (None, 0, -1, float("inf"), float("nan"), 2**54):
            with self.subTest(value=value), self.assertRaises(ValueError):
                align_video_frames("wan", value)
        with self.assertRaises(ValueError):
            validate_video_frames("wan", 8)
        with self.assertRaises(ValueError):
            validate_video_frames("ltx2", 5)
        with self.assertRaises(ValueError):
            video_fps("ltx2", 61)
        self.assertEqual(video_fps("wan", 120), 120)

    def test_wan_endpoint_combinations_and_inactive_inputs(self):
        first, last = object(), object()
        self.assertEqual(select_video_inputs("wan", TEXT_TO_VIDEO, first, last), (None, None))
        for left, right in ((first, None), (None, last), (first, last)):
            self.assertEqual(select_video_inputs("wan", IMAGE_TO_VIDEO, left, right), (left, right))
        with self.assertRaises(ValueError):
            select_video_inputs("wan", IMAGE_TO_VIDEO, None, None)

    def test_ltx_and_image_model_restrictions(self):
        first, last = object(), object()
        self.assertEqual(select_video_inputs("ltx2", IMAGE_TO_VIDEO, first, None), (first, None))
        with self.assertRaises(ValueError):
            select_video_inputs("ltx2", IMAGE_TO_VIDEO, first, last)
        with self.assertRaises(ValueError):
            select_video_inputs("xl", TEXT_TO_VIDEO, None, None)


if __name__ == "__main__":
    unittest.main()
