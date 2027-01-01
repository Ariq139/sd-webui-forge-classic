"""Test native adapter routing with injected generators, no weights required."""
from contextlib import contextmanager
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from modules.video.progressive import Plan, VideoRequest, run_progressive
from modules.video.progressive.audio import audio_export
from modules.video.progressive.continuation import (
    LTXContinuation, WanContinuation, clip_geometry, continuation_policy, sample_position, section_audio,
)
from modules.video.progressive.resume import PersistentHistory, locked_job, read_manifest


def admit(*args):
    pass


def raw_writer():
    return [sys.executable, "-c", "import sys; open(sys.argv[1], 'wb').write(sys.stdin.buffer.read())"]


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "video.raw"
        self.request = VideoRequest(25, 4, 2, 16, 42)

    def test_section_alignment_and_mapping(self):
        for ratio in (4, 8):
            for total in range(ratio+1, 150, ratio):
                for size in range(ratio+1, 60, ratio):
                    for direction in ("forward", "backward"):
                        request = VideoRequest(total, 4, 2, 16, 42)
                        plan = Plan(request, continuation_policy(request, size, ratio, backward=direction == "backward"))
                        offset = 0
                        for section in plan:
                            generated, trim = clip_geometry(section, direction)
                            self.assertLessEqual(generated, size)
                            self.assertEqual((generated-1) % ratio, 0)
                            self.assertEqual(len(range(generated)[trim]), section.frames)
                            for i in range(section.start, section.stop):
                                self.assertEqual(plan.location(i), (section.index, offset))
                                offset += 1
                        self.assertEqual(offset, total)

    def wan(self, *, first=True, last=True, fail=None, calls=None):
        anchor_first = Image.new("RGB", (4, 2), (200, 0, 0)) if first else None
        anchor_last = Image.new("RGB", (4, 2), (250, 0, 0)) if last else None
        calls = [] if calls is None else calls
        def generate(**kw):
            calls.append(kw["seed"])
            # Distinguish sections by expected deterministic seed, not invocation count.
            plan = Plan(self.request, continuation_policy(self.request, 9, 4, backward=not first))
            section = next(s for s in plan if s.seed == kw["seed"])
            if fail == section.index:
                raise RuntimeError("injected generation failure")
            expected, trim = clip_geometry(section, plan.policy.direction)
            self.assertEqual(kw["frames"], expected)
            if first:
                self.assertEqual(np.asarray(kw["first"])[0, 0, 0], 200 if not section.index else section.start-1)
                self.assertEqual(kw["last"] is not None, last and section.stop == self.request.frames)
            else:
                self.assertIsNone(kw["first"])
                self.assertEqual(np.asarray(kw["last"])[0, 0, 0], 250 if not section.index else section.stop)
            start = section.start - (section.index > 0 and first)
            stop = section.stop + (section.index > 0 and not first)
            kw["_frame_sink"](np.full(self.request.frame_shape, i, dtype=np.uint8) for i in range(start, stop))
            return "progressive-section", "ok"
        return WanContinuation({}, anchor_first, anchor_last, 9, generate=generate, admit_host=admit)

    def test_wan_endpoint_combinations(self):
        for first, last in ((True, True), (True, False), (False, True)):
            run_progressive(self.request, self.wan(first=first, last=last), raw_writer(), self.output,
                            scratch_dir=self.root, admit_host=admit)
            data = np.fromfile(self.output, dtype=np.uint8).reshape(25, *self.request.frame_shape)
            np.testing.assert_array_equal(data[:, 0, 0, 0], np.arange(25))

    def test_resume_preserves_prefix_and_recovers_dirty_tail(self):
        folder = self.root / "checkpoint"
        folder.mkdir()
        calls = []
        self.output.write_bytes(b"previous")
        with self.assertRaisesRegex(RuntimeError, "injected"):
            run_progressive(self.request, self.wan(fail=1, calls=calls), raw_writer(), self.output,
                            resume_root=folder, signature="same", admit_host=admit)
        self.assertEqual(read_manifest(folder)["committed_frames"], 9)
        self.assertEqual(self.output.read_bytes(), b"previous")
        # Simulate process death after raw data and context writes, but before manifest commit.
        with (folder / "frames.rgb").open("ab") as file:
            file.write(b"dirty tail")
        (folder / "section-1").mkdir()
        (folder / ".pending-context").mkdir()
        resumed = []
        run_progressive(self.request, self.wan(calls=resumed), raw_writer(), self.output,
                        resume_root=folder, signature="same", admit_host=admit)
        self.assertEqual(resumed[0], calls[1])
        self.assertEqual(len(resumed), 2)
        self.assertFalse((folder / "section-1").exists())
        self.assertFalse((folder / ".pending-context").exists())
        self.assertEqual((folder / "frames.rgb").stat().st_size, self.request.frames*self.request.frame_bytes)
        np.testing.assert_array_equal(np.fromfile(self.output, dtype=np.uint8).reshape(25, *self.request.frame_shape)[:, 0, 0, 0], np.arange(25))
        # A completed job can be exported again without opening a model.
        calls.clear()
        run_progressive(self.request, self.wan(calls=calls), raw_writer(), self.output,
                        resume_root=folder, signature="same", admit_host=admit)
        self.assertEqual(calls, [])
        with self.assertRaisesRegex(ValueError, "Resume settings"):
            run_progressive(self.request, self.wan(), raw_writer(), self.output,
                            resume_root=folder, signature="changed", admit_host=admit)

    def test_manifest_failure_does_not_commit_section(self):
        folder = self.root / "checkpoint"
        folder.mkdir()
        original = PersistentHistory._checkpoint
        def fail_after_write(history):
            if history.committed_sections:
                raise OSError("manifest write failure")
            original(history)
        with patch.object(PersistentHistory, "_checkpoint", fail_after_write):
            with self.assertRaisesRegex(OSError, "manifest write"):
                run_progressive(self.request, self.wan(), raw_writer(), self.output,
                                resume_root=folder, signature="same", admit_host=admit)
        self.assertEqual(read_manifest(folder)["committed_sections"], 0)
        self.assertFalse(self.output.exists())
        run_progressive(self.request, self.wan(), raw_writer(), self.output,
                        resume_root=folder, signature="same", admit_host=admit)
        self.assertEqual(read_manifest(folder)["committed_frames"], 25)

    def test_job_lock_and_invalid_id(self):
        identifier = "a"*32
        with locked_job(self.root, identifier, create=True):
            with self.assertRaisesRegex(RuntimeError, "already running"):
                with locked_job(self.root, identifier):
                    pass
        with locked_job(self.root, identifier):
            pass
        with self.assertRaises(ValueError):
            with locked_job(self.root, "../escape", create=True):
                pass

    def test_audio_rounding_and_overlap(self):
        request = VideoRequest(97, 4, 2, 29, 42)
        plan = Plan(request, continuation_policy(request, 25, 8))
        rate = 24000
        count = 0
        for section in plan:
            generated, _ = clip_geometry(section, "forward")
            audio = np.ones((2, sample_position(generated, rate, request.fps)), dtype=np.float32)
            trimmed = section_audio(audio, rate, request.fps, section)
            count += trimmed.shape[1]
            self.assertEqual(trimmed[0, -1], 0)
            if section.index:
                self.assertEqual(trimmed[0, 0], 0)
        self.assertEqual(count, sample_position(request.frames, rate, request.fps))
        with self.assertRaises(ValueError):
            section_audio(np.zeros(1, dtype=np.float32), rate, request.fps, plan.section(0))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
    def test_ltx_continuation_and_real_audiovisual_export(self):
        request = VideoRequest(25, 4, 2, 25, 42)
        rate = 24000
        plan = Plan(request, continuation_policy(request, 9, 8))
        calls = []
        def generate(**kw):
            section = plan.section(len(calls))
            calls.append(kw["image"])
            if section.index:
                self.assertEqual(np.asarray(kw["image"])[0, 0, 0], section.start-1)
            else:
                self.assertIsNone(kw["image"])
            frames = kw["frames"]
            start = section.start - bool(section.index)
            video = np.stack([np.full(request.frame_shape, i, dtype=np.uint8) for i in range(start, start+frames)])
            audio = np.ones((1, sample_position(frames, rate, request.fps)), dtype=np.float32)*.05
            kw["_section_sink"](video, audio, rate)
            return "progressive-section", "ok"
        adapter = LTXContinuation({"include_audio": True}, None, 9, audio_rate=rate, generate=generate, admit_host=admit)
        output = self.root / "movie.mp4"
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "4x2", "-r", "25", "-i", "-"]
        run_progressive(request, adapter, cmd, output, scratch_dir=self.root, admit_host=admit,
                        prepare_export=audio_export(["-c:v", "libx264", "-pix_fmt", "yuv420p"]))
        probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(output)]))
        video, audio = probe["streams"]
        self.assertEqual(int(video["nb_frames"]), request.frames)
        self.assertEqual(int(audio["sample_rate"]), rate)
        self.assertAlmostEqual(float(audio["duration"]), request.frames/request.fps, places=3)
        self.assertEqual(len(calls), 3)
        self.assertEqual(list(self.root.iterdir()), [output])


if __name__ == "__main__":
    unittest.main()
