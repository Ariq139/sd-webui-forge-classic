"""Progressive foundation tests; no model weights or CUDA required."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from modules.video.progressive import (
    ContextRecord, Plan, SectionPolicy, SectionResult, VideoRequest, run_progressive,
)
from modules.video.progressive.history import DiskHistory
from modules.video.progressive import runner


def admit(*args):
    pass


def raw_writer():
    return [sys.executable, "-c", "import sys; open(sys.argv[1], 'wb').write(sys.stdin.buffer.read())"]


class ToyAdapter:
    def __init__(self, direction="forward", fail=None):
        self.direction = direction
        self.fail = fail
        self.closed = False
        self.opens = 0
        self.generators_closed = 0

    def policy(self, request):
        return SectionPolicy(4, 2, self.direction, context_bytes_per_section=16)

    @contextmanager
    def open(self, request, plan):
        self.opens += 1
        self.request = request
        try:
            yield self
        finally:
            self.closed = True

    def generate(self, section, history, check_cancelled):
        assert history.committed_sections == section.index
        if section.index:
            previous = history.read_context(section.index-1, "latent")
            assert previous[0] == section.index-1
            for i in range(section.context_start, section.context_stop):
                assert history.read_frame(i)[0, 0, 0] == i
        def frames():
            try:
                for i in range(section.start, section.stop):
                    # Interleave reads with writes to exercise shared-file seek.
                    if section.index:
                        history.read_frame(section.context_start)
                    if self.fail == "short" and i == section.stop-1:
                        return
                    if self.fail == "error" and i == section.start+1:
                        raise RuntimeError("sampling failed")
                    yield np.full(self.request.frame_shape, i, dtype=np.uint8)
                if self.fail == "extra":
                    yield np.zeros(self.request.frame_shape, dtype=np.uint8)
            finally:
                self.generators_closed += 1
        def context():
            yield ContextRecord("latent", np.array([section.index], dtype=np.int32))
            if self.fail == "duplicate":
                yield ContextRecord("LATENT", np.array([1], dtype=np.int32))
            if self.fail == "oversize":
                yield ContextRecord("big", np.zeros(32, dtype=np.uint8))
        return SectionResult(frames(), context())


class CloseAwareIterator:
    def __init__(self, values):
        self.values = iter(values)
        self.pulls = 0
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        self.pulls += 1
        return next(self.values)

    def close(self):
        self.closed = True


class TrackedAdapter(ToyAdapter):
    def generate(self, section, history, check_cancelled):
        self.frames = CloseAwareIterator(np.zeros(self.request.frame_shape, dtype=np.uint8)
                                         for _ in range(section.frames))
        self.context = CloseAwareIterator((ContextRecord("latent", np.array([section.index])),))
        return SectionResult(self.frames, self.context)


class ProgressiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.request = VideoRequest(11, 4, 2, 16, 42)
        self.output = self.root / "video.raw"

    def run_clip(self, adapter, **kwargs):
        return run_progressive(self.request, adapter, raw_writer(), self.output,
                               scratch_dir=self.root, admit_host=admit, **kwargs)

    def test_lazy_plan_and_reproducible_seeds(self):
        for direction in ("forward", "backward"):
            policy = SectionPolicy(4, 2, direction)
            plan = Plan(self.request, policy)
            sections = list(plan)
            self.assertEqual(sum(s.frames for s in sections), 11)
            self.assertEqual(len({s.seed for s in sections}), 3)
            self.assertEqual(sections, list(Plan(self.request, policy)))
            self.assertEqual(sorted(i for s in sections for i in range(s.start, s.stop)), list(range(11)))
            self.assertEqual(sections[0].context_start, sections[0].context_stop)
            self.assertEqual(sorted(plan.location(i)[1] for i in range(11)), list(range(11)))
        enormous = Plan(VideoRequest(10**12, 4, 2, 16, 42), SectionPolicy(4))
        self.assertEqual(enormous.count, 250_000_000_000)
        self.assertEqual(enormous.section(enormous.count-1).stop, 10**12)

    def test_invalid_geometry(self):
        for args in ((0, 4, 2, 16, 42), (11, 4, 2, 0, 42), (11, 4, 2, 16, -1)):
            with self.assertRaises(ValueError):
                VideoRequest(*args)
        for policy in ((0,), (4, -1), (4, 0, "sideways")):
            with self.assertRaises(ValueError):
                SectionPolicy(*policy)

    def test_forward_and_backward_playback(self):
        for direction in ("forward", "backward"):
            adapter = ToyAdapter(direction)
            progress = []
            report = self.run_clip(adapter, progress=progress.append)
            self.assertEqual((report.frames, report.sections, report.seed), (11, 3, 42))
            data = np.fromfile(self.output, dtype=np.uint8).reshape(11, *self.request.frame_shape)
            np.testing.assert_array_equal(data[:, 0, 0, 0], np.arange(11))
            self.assertEqual([p.completed_frames for p in progress], [4, 8, 11])
            self.assertTrue(adapter.closed)
            self.assertEqual(adapter.generators_closed, 3)
            self.assertEqual(list(self.root.iterdir()), [self.output])

    def test_failed_section_never_publishes(self):
        self.output.write_bytes(b"previous")
        for failure in ("short", "extra", "duplicate", "oversize", "error"):
            with self.subTest(failure=failure):
                adapter = ToyAdapter(fail=failure)
                with self.assertRaises((ValueError, RuntimeError, OSError)):
                    self.run_clip(adapter)
                self.assertTrue(adapter.closed)
                self.assertEqual(adapter.generators_closed, 1)
                self.assertEqual(self.output.read_bytes(), b"previous")
                self.assertEqual(list(self.root.iterdir()), [self.output])

    def test_cancel_between_sections(self):
        adapter = ToyAdapter()
        cancelled = False
        def progress(value):
            nonlocal cancelled
            cancelled = True
        def check():
            if cancelled:
                raise InterruptedError()
        with self.assertRaises(InterruptedError):
            self.run_clip(adapter, progress=progress, check_cancelled=check)
        self.assertTrue(adapter.closed)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_cancel_during_export(self):
        adapter = ToyAdapter()
        self.output.write_bytes(b"previous")
        export_checks = 0
        def check():
            nonlocal export_checks
            if adapter.closed:
                export_checks += 1
                if export_checks == 4:
                    raise InterruptedError()
        with self.assertRaises(InterruptedError):
            self.run_clip(adapter, check_cancelled=check)
        self.assertEqual(export_checks, 4)
        self.assertEqual(self.output.read_bytes(), b"previous")
        self.assertEqual(list(self.root.iterdir()), [self.output])

    def test_live_host_admission_failure(self):
        adapter = ToyAdapter()
        self.output.write_bytes(b"previous")
        def refuse(size, label):
            raise MemoryError(label)
        with self.assertRaises(MemoryError):
            run_progressive(self.request, adapter, raw_writer(), self.output,
                            scratch_dir=self.root, admit_host=refuse)
        self.assertTrue(adapter.closed)
        self.assertEqual(self.output.read_bytes(), b"previous")
        self.assertEqual(list(self.root.iterdir()), [self.output])

    def test_disk_preflight_and_context_budget(self):
        adapter = ToyAdapter()
        with self.assertRaises(OSError):
            self.run_clip(adapter, max_disk_bytes=1)
        self.assertEqual(adapter.opens, 0)
        with self.assertRaises(OSError):
            self.run_clip(adapter, max_disk_bytes=self.request.frames*self.request.frame_bytes)
        self.assertTrue(adapter.closed)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_uncommitted_history_and_rollback(self):
        plan = Plan(self.request, SectionPolicy(4, 2, context_bytes_per_section=16))
        with DiskHistory(self.root, plan, admit_host=admit) as history:
            section = plan.section(0)
            with self.assertRaises(IndexError):
                history.view.read_frame(0)
            with self.assertRaises(IndexError):
                history.view.read_context(0, "latent")
            frame = np.zeros(self.request.frame_shape, dtype=np.uint8)
            with self.assertRaises(ValueError):
                history.commit(section, SectionResult([frame]), admit)
            self.assertEqual(history.committed_frames, 0)
            self.assertEqual((self.root / "frames.rgb").stat().st_size, 0)
            history.commit(section, SectionResult([frame]*4, [ContextRecord("latent", np.array([9]))]), admit)
            self.assertEqual(history.view.read_context(0, "LATENT")[0], 9)
            with self.assertRaises(IndexError):
                history.view.read_frame(4)
            with self.assertRaises(RuntimeError):
                list(history.playback(admit))

    def test_bad_context_names_and_dtypes(self):
        plan = Plan(self.request, SectionPolicy(4, context_bytes_per_section=32))
        frame = np.zeros(self.request.frame_shape, dtype=np.uint8)
        with DiskHistory(self.root, plan, admit_host=admit) as history:
            for record in (ContextRecord("../escape", np.array([1])), ContextRecord("NUL", np.array([1])),
                           ContextRecord("obj", np.array([object()])), ContextRecord("empty", np.array([]))):
                with self.assertRaises(ValueError):
                    history.commit(plan.section(0), SectionResult([frame]*4, [record]), admit)
            self.assertEqual(history.committed_sections, 0)

    def test_geometry_across_short_and_partial_sections(self):
        for total in range(1, 40):
            for size in range(1, 15):
                for context in (0, 1, 5, 80):
                    for direction in ("forward", "backward"):
                        plan = Plan(VideoRequest(total, 4, 2, 16, 42),
                                    SectionPolicy(size, context, direction))
                        committed = set()
                        record = 0
                        for section in plan:
                            self.assertLessEqual(section.frames, size)
                            self.assertTrue(set(range(section.context_start, section.context_stop)) <= committed)
                            for frame in range(section.start, section.stop):
                                self.assertNotIn(frame, committed)
                                self.assertEqual(plan.location(frame), (section.index, record))
                                committed.add(frame)
                                record += 1
                        self.assertEqual(committed, set(range(total)))

    def test_cancel_after_generation_before_first_pull(self):
        adapter = TrackedAdapter()
        def check():
            if hasattr(adapter, "frames"):
                raise InterruptedError()
        with self.assertRaises(InterruptedError):
            self.run_clip(adapter, check_cancelled=check)
        self.assertEqual(adapter.frames.pulls, 0)
        self.assertEqual(adapter.context.pulls, 0)
        self.assertTrue(adapter.frames.closed and adapter.context.closed and adapter.closed)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_cancel_before_advancing_iterator(self):
        iterator = CloseAwareIterator((1, 2))
        cancelled = False
        def check():
            if cancelled:
                raise InterruptedError()
        checked = DiskHistory._checked_items(iterator, check)
        self.assertEqual(next(checked), 1)
        cancelled = True
        with self.assertRaises(InterruptedError):
            next(checked)
        self.assertEqual(iterator.pulls, 1)

    def test_disk_loss_closes_unconsumed_iterators(self):
        adapter = TrackedAdapter()
        original = DiskHistory._room
        checks = 0
        def lose_space(history, **kwargs):
            nonlocal checks
            checks += 1
            if checks == 2:
                raise OSError("disk filled before section commit")
            return original(history, **kwargs)
        with patch.object(DiskHistory, "_room", lose_space):
            with self.assertRaisesRegex(OSError, "disk filled"):
                self.run_clip(adapter)
        self.assertEqual(adapter.frames.pulls, 0)
        self.assertEqual(adapter.context.pulls, 0)
        self.assertTrue(adapter.frames.closed and adapter.context.closed and adapter.closed)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_scratch_cleanup_failure_preserves_previous_output(self):
        self.output.write_bytes(b"previous")
        class FailingCleanup(tempfile.TemporaryDirectory):
            def __exit__(self, *args):
                super().__exit__(*args)
                raise OSError("scratch cleanup failed")
        adapter = ToyAdapter()
        with patch.object(runner, "TemporaryDirectory", FailingCleanup):
            with self.assertRaisesRegex(OSError, "scratch cleanup failed"):
                self.run_clip(adapter)
        self.assertTrue(adapter.closed)
        self.assertEqual(self.output.read_bytes(), b"previous")
        self.assertEqual(list(self.root.iterdir()), [self.output])

    def test_cancel_after_scratch_cleanup_before_publication(self):
        self.output.write_bytes(b"previous")
        cleaned = False
        class TrackedCleanup(tempfile.TemporaryDirectory):
            def __exit__(self, *args):
                nonlocal cleaned
                super().__exit__(*args)
                cleaned = True
        def check():
            if cleaned:
                raise InterruptedError()
        with patch.object(runner, "TemporaryDirectory", TrackedCleanup):
            with self.assertRaises(InterruptedError):
                self.run_clip(ToyAdapter(), check_cancelled=check)
        self.assertTrue(cleaned)
        self.assertEqual(self.output.read_bytes(), b"previous")
        self.assertEqual(list(self.root.iterdir()), [self.output])

    def test_invalid_export_inputs_rejected_before_model_open(self):
        adapter = ToyAdapter()
        for command in (None, "ffmpeg", b"ffmpeg", [], iter(()), [""], ["ffmpeg", None], ["a\x00b"]):
            with self.subTest(command=command), self.assertRaises(ValueError):
                run_progressive(self.request, adapter, command, self.output, scratch_dir=self.root, admit_host=admit)
        with self.assertRaises(ValueError):
            run_progressive(self.request, adapter, raw_writer(), self.root, scratch_dir=self.root, admit_host=admit)
        self.assertEqual(adapter.opens, 0)
        self.assertEqual(list(self.root.iterdir()), [])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
    def test_real_ffmpeg_export(self):
        output = self.root / "video.mp4"
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "4x2", "-r", "16", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p"]
        report = run_progressive(self.request, ToyAdapter("backward"), cmd, output,
                                 scratch_dir=self.root, admit_host=admit)
        count = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                        "-show_entries", "stream=nb_frames", "-of", "csv=p=0", report.path], text=True)
        self.assertEqual(int(count.strip()), self.request.frames)


if __name__ == "__main__":
    unittest.main()
