"""Frame-length shortcuts for existing video controls; no model imports."""
from math import floor, isfinite


def frame_range(architecture, cadence):
    """Mirror the existing shared preset slider lattice.

    Cadence is the configured frame-count step, not necessarily export FPS.
    LTX uses 8n+1 geometry; native Forge video currently exports at 16 FPS.
    """
    if not isfinite(cadence) or cadence <= 1 or int(cadence) != cadence:
        return None
    cadence = int(cadence)
    return (9, cadence * 30 + 1, 8) if architecture == "ltx2" else (1, cadence * 15 + 1, cadence)


def frames_for_seconds(seconds, fps, minimum, maximum, step):
    if (not all(isfinite(x) for x in (seconds, fps, minimum, maximum, step))
            or seconds <= 0 or fps <= 0 or minimum < 1 or maximum < minimum or step < 1):
        raise ValueError("Invalid video duration or frame range.")
    # Frame counts include an initial frame. Round onto the slider lattice,
    # then clamp to its last legal value rather than an off-lattice maximum.
    last = int((maximum - minimum) // step)
    index = min(last, max(0, floor((seconds * fps + 1 - minimum) / step + 0.5)))
    return int(minimum + index * step)


def duration_text(frames, fps, minimum, maximum, step):
    try:
        if (not all(isfinite(v) for v in (frames, fps, minimum, maximum, step))
                or fps <= 0 or step <= 0 or int(frames) != frames
                or not minimum <= frames <= maximum or (frames - minimum) % step):
            return "Choose a frame count on the supported slider increments."
    except (TypeError, ValueError, OverflowError):
        return "Choose a valid frame count and FPS."
    if frames == 1:
        return "1 frame — still image. Choose a longer duration for video."
    return f"{int(frames)} frames · about {frames / fps:.2f} s at {fps:g} FPS (export duration)."
