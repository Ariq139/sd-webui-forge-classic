"""Disk-backed chronological LTX PCM assembly and final mux."""
from pathlib import Path
import shutil

import numpy as np

from .continuation import sample_position


def audio_export(video_options):
    """Return the runner export hook. Input command contains raw RGB only."""
    def prepare(history, plan, command, directory, check_cancelled):
        first = history.read_context(0, "audio_rate")
        if first.shape != (1,) or first.dtype.kind not in "iu" or first[0] <= 0:
            raise ValueError("Invalid progressive audio rate")
        rate = int(first[0])
        channels = None
        path = Path(directory) / "audio.f32"
        total = 0
        # A forward audio adapter is required; do not concatenate reverse
        # generation order and accidentally invert the soundtrack.
        if plan.policy.direction != "forward":
            raise ValueError("Progressive audio export requires forward sections")
        with path.open("wb") as stream:
            for section in plan:
                check_cancelled()
                if not np.array_equal(history.read_context(section.index, "audio_rate"), first):
                    raise ValueError("Progressive audio sample rate changed")
                data = history.read_context(section.index, "audio")
                wanted = sample_position(section.stop, rate, plan.request.fps)-sample_position(section.start, rate, plan.request.fps)
                if (data.ndim != 2 or data.shape[1] != wanted or not 1 <= data.shape[0] <= 8
                        or data.dtype != np.float32):
                    raise ValueError("Invalid progressive audio geometry")
                if channels is None:
                    channels = data.shape[0]
                    required = sample_position(plan.request.frames, rate, plan.request.fps)*channels*4
                    if shutil.disk_usage(directory).free < required:
                        raise OSError("Insufficient disk space for final audio timeline")
                if data.shape[0] != channels:
                    raise ValueError("Progressive audio channel count changed")
                for start in range(0, wanted, rate):
                    check_cancelled()
                    part = np.ascontiguousarray(data[:, start:start+rate].T, dtype="<f4")
                    stream.write(memoryview(part).cast("B"))
                total += wanted
                del data
        check_cancelled()
        if total != sample_position(plan.request.frames, rate, plan.request.fps):
            raise RuntimeError("Incomplete progressive audio timeline")
        return [*command, "-f", "f32le", "-ar", str(rate), "-ac", str(channels),
                "-i", str(path), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", *video_options]
    return prepare
