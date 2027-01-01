"""Opt-in endpoint continuation adapters; not trained context packing."""
from contextlib import contextmanager
from math import ceil

import numpy as np
from PIL import Image

from .history import ContextRecord
from .plan import SectionPolicy, integer
from .runner import SectionResult


def continuation_policy(request, section_frames, ratio, *, backward=False, context_bytes=0):
    integer(section_frames, "section frames", ratio+1)
    if (section_frames-1) % ratio or request.frames < ratio+1 or (request.frames-1) % ratio:
        raise ValueError(f"Section and total frame counts must follow {ratio}n+1")
    # The initial section retains its first frame. Subsequent sections
    # generate one additional shared endpoint and discard that duplicate.
    return SectionPolicy(section_frames-1, 1, "backward" if backward else "forward",
                         context_bytes, initial_extra_frames=1)


def clip_geometry(section, direction):
    if not section.index:
        return section.frames, slice(None)
    return section.frames+1, slice(1, None) if direction == "forward" else slice(None, -1)


class WanContinuation:
    def __init__(self, settings, first, last, section_frames, *, generate=None, admit_host=None):
        self.settings = dict(settings)
        self.first, self.last = first, last
        self.section_frames = section_frames
        self.generate_clip = generate
        self.admit_host = admit_host
        if first is None and last is None:
            raise ValueError("Wan progressive generation requires an I2V checkpoint and at least one endpoint")
        if self.settings.get("save_frames"):
            raise ValueError("Disable individual frame saving for progressive Wan generation")

    def policy(self, request):
        return continuation_policy(request, self.section_frames, 4, backward=self.first is None)

    @contextmanager
    def open(self, request, plan):
        self.request, self.plan = request, plan
        if self.generate_clip is None:
            from modules.generation.video_generation import generate_wan
            self.generate_clip = generate_wan
        if self.admit_host is None:
            from backend.memory.pressure.video_budget import require_host_room
            self.admit_host = require_host_room
        yield self

    def generate(self, section, history, check_cancelled):
        from modules.generation.video_workflow import IMAGE_TO_VIDEO
        direction = self.plan.policy.direction
        frames, trim = clip_geometry(section, direction)
        first = self.first if section.start == 0 else None
        last = self.last if section.stop == self.request.frames else None
        if section.index:
            anchor = section.start-1 if direction == "forward" else section.stop
            image = Image.fromarray(history.read_frame(anchor))
            if direction == "forward":
                first = image
            else:
                last = image

        # One bounded section, not a growing gallery. Reset this buffer on
        # every sink invocation: causal decode may retry from the same latents.
        self.admit_host(frames*self.request.frame_bytes, "Wan progressive section")
        values = np.empty((frames, *self.request.frame_shape), dtype=np.uint8)
        captured = False

        def sink(items):
            nonlocal captured
            captured = False
            count = 0
            for item in items:
                check_cancelled()
                if (count >= frames or not isinstance(item, np.ndarray)
                        or item.shape != self.request.frame_shape or item.dtype != np.uint8):
                    raise ValueError("Wan section returned unexpected RGB geometry")
                values[count] = item
                count += 1
            if count != frames:
                raise ValueError("Wan section returned incomplete frames")
            captured = True

        check_cancelled()
        path, message = self.generate_clip(**dict(self.settings, mode=IMAGE_TO_VIDEO,
            first=first, last=last, frames=frames, seed=section.seed, _frame_sink=sink))
        check_cancelled()
        if path != "progressive-section" or not captured:
            raise RuntimeError(str(message))
        return SectionResult(iter(values[trim]))


def sample_position(frame, rate, fps):
    # Exact integer rounding on the global timeline avoids accumulated drift.
    return (2*frame*rate + fps)//(2*fps)


def section_audio(value, rate, fps, section, *, fade_ms=10):
    """Trim the duplicated image-conditioning interval and smooth hard joins.

    This is independent segment audio, not a learned continuation of speech.
    Short codec-duration rounding may be zero-padded; larger gaps are errors.
    """
    audio = np.asarray(value, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio[None, :]
    if audio.ndim != 2 or not 1 <= audio.shape[0] <= 8 or not np.isfinite(audio).all():
        raise ValueError("Unsupported or non-finite LTX section audio")
    skip = sample_position(1, rate, fps) if section.index else 0
    wanted = sample_position(section.stop, rate, fps)-sample_position(section.start, rate, fps)
    available = max(0, min(wanted, audio.shape[1]-skip))
    if wanted-available > max(ceil(rate/fps), rate//10):
        raise ValueError("LTX section audio is substantially shorter than the video timeline")
    result = np.zeros((audio.shape[0], wanted), dtype=np.float32)
    result[:, :available] = audio[:, skip:skip+available]
    fade = min(wanted//2, rate*fade_ms//1000)
    if fade:
        if section.index:
            result[:, :fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        result[:, -fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return result


class LTXContinuation:
    def __init__(self, settings, first, section_frames, *, audio_rate=24000, generate=None, admit_host=None):
        self.settings = dict(settings)
        self.first = first
        self.section_frames = section_frames
        self.audio_rate = audio_rate
        self.generate_clip = generate
        self.admit_host = admit_host

    def policy(self, request):
        integer(self.audio_rate, "audio sample rate")
        capacity = min(request.frames, self.section_frames)
        # The existing native writer accepts up to eight audio channels.
        context = 8*4*(ceil(capacity*self.audio_rate/request.fps)+1)+8 if self.settings["include_audio"] else 0
        return continuation_policy(request, self.section_frames, 8, context_bytes=context)

    @contextmanager
    def open(self, request, plan):
        self.request, self.plan = request, plan
        if self.generate_clip is None:
            from modules.interface.ui_ltx2_video import generate
            self.generate_clip = generate
        if self.admit_host is None:
            from backend.memory.pressure.video_budget import require_host_room
            self.admit_host = require_host_room
        yield self

    def generate(self, section, history, check_cancelled):
        frames, trim = clip_geometry(section, "forward")
        first = self.first if not section.index else Image.fromarray(history.read_frame(section.start-1))
        captured = None

        def sink(video, audio, rate):
            nonlocal captured
            if (not isinstance(video, np.ndarray) or video.shape != (frames, *self.request.frame_shape)
                    or not (video.dtype == np.uint8 or np.issubdtype(video.dtype, np.floating))):
                raise ValueError("LTX section returned unexpected video geometry")
            records = ()
            if self.settings["include_audio"]:
                if audio is None or rate != self.audio_rate:
                    raise ValueError("LTX section audio rate differs from its declared vocoder rate")
                self.admit_host(8*4*(sample_position(section.stop, rate, self.request.fps)-
                                      sample_position(section.start, rate, self.request.fps)), "LTX progressive audio")
                data = audio.detach().cpu().numpy() if hasattr(audio, "detach") else audio
                pcm = section_audio(data, rate, self.request.fps, section)
                records = (ContextRecord("audio", pcm), ContextRecord("audio_rate", np.array([rate], dtype=np.int64)))
            captured = (video, records)

        check_cancelled()
        path, message = self.generate_clip(**dict(self.settings, image=first, frames=frames,
                                                   seed=section.seed, _section_sink=sink))
        check_cancelled()
        if path != "progressive-section" or captured is None:
            raise RuntimeError(str(message))
        video, records = captured

        def rgb():
            for frame in video[trim]:
                check_cancelled()
                if frame.dtype == np.uint8:
                    yield frame
                else:
                    if not np.isfinite(frame).all():
                        raise ValueError("Non-finite LTX video pixels")
                    yield (np.clip(frame, 0, 1)*255).astype(np.uint8)

        return SectionResult(rgb(), records)
