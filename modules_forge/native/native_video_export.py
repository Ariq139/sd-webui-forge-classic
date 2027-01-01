"""Bounded native video export using the same atomic FFmpeg owner as Wan.

Diffusers still owns LTX VAE decoding and may return a full float clip.
Only the additional RGB byte conversion is streamed here.
"""
import os
import shutil
import tempfile
from contextlib import closing

import numpy as np

from modules.video.video_stream import encode_frames


def _supported(video, audio, rate):
    if (not isinstance(video, np.ndarray) or video.ndim != 4
            or video.shape[-1] != 3 or min(video.shape) <= 0
            or video.shape[1] % 2 or video.shape[2] % 2
            or not (video.dtype == np.uint8 or np.issubdtype(video.dtype, np.floating))):
        return False
    if audio is None:
        return True
    return (audio.device.type == "cpu" and audio.ndim in (1, 2)
            and (audio.ndim == 1 or 1 <= audio.shape[0] <= 8)
            and audio.numel() > 0 and rate is not None and rate > 0)


def rgb_frames(video, check_active):
    for frame in video:
        check_active()
        if frame.dtype == np.uint8:
            yield frame
        else:
            if not np.isfinite(frame).all():
                raise ValueError("LTX decoded non-finite pixels")
            # Diffusers numpy video is RGB in [0, 1].
            value = np.clip(frame, 0, 1)
            value *= 255
            yield value.astype(np.uint8)
    check_active()


def encode_ltx_video(video, fps, audio, rate, output, check_active):
    executable = shutil.which("ffmpeg")
    if executable is None or not _supported(video, audio, rate):
        from diffusers.utils import encode_video
        check_active()
        encode_video(video, fps=fps, audio=audio, audio_sample_rate=rate, output_path=output)
        check_active()
        return
    shape = tuple(video.shape[1:])
    height, width, _ = shape
    command = [executable, "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
               "-framerate", str(fps), "-i", "-"]
    audio_path = None
    try:
        if audio is not None:
            # Keep float audio, do not introduce an intermediate PCM16 loss.
            with tempfile.NamedTemporaryFile(prefix=".forge-audio-", suffix=".f32",
                                             dir=os.path.dirname(output), delete=False) as file:
                audio_path = file.name
                data = audio.detach().numpy()
                if data.ndim == 1:
                    data = data[None, :]
                for start in range(0, data.shape[-1], max(1, int(rate))):
                    check_active()
                    chunk = np.ascontiguousarray(data[:, start:start+int(rate)].T, dtype="<f4")
                    file.write(memoryview(chunk).cast("B"))
            command += ["-f", "f32le", "-ar", str(int(rate)), "-ac", str(data.shape[0]),
                        "-i", audio_path, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac"]
        command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart"]
        with closing(rgb_frames(video, check_active)) as frames:
            encode_frames(command, output, shape, frames, before_publish=check_active)
        check_active()
    finally:
        if audio_path is not None:
            os.unlink(audio_path)
