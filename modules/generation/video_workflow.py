"""Frame geometry for legacy and dedicated video controls; no model imports."""
from dataclasses import dataclass
from math import floor, isfinite

@dataclass(frozen=True)
class VideoProfile:
    minimum: int
    step: int
    resolution_multiple: int
    default_fps: int
    default_frames: int
    fps_option: str | None = None
    max_fps: int | None = None
    last_frame: bool = False
    native_image_tabs: bool = True
    adapter: str = ""
    progressive_overlap: int | None = None
    progressive_requires_endpoint: bool = False
    legacy_minimum: int = 1
    legacy_step: int | None = None
    legacy_duration: int = 15


VIDEO_PROFILES = {
    "wan": VideoProfile(5, 4, 16, 16, 81, last_frame=True, adapter="wan",
                        progressive_overlap=1, progressive_requires_endpoint=True),
    "ltx2": VideoProfile(9, 8, 32, 24, 121, fps_option="ltx2_fps", max_fps=60,
                         native_image_tabs=False, adapter="ltx2", progressive_overlap=1,
                         legacy_minimum=9, legacy_step=8, legacy_duration=30),
}


# Nominal 16:9 base resolutions. Both dimensions are aligned to the
# selected model rather than introducing a separate geometry convention.
VIDEO_SETTING_PRESETS = {
    "360p / 15 FPS": (640, 360, 15),
    "360p / 24 FPS": (640, 360, 24),
    "480p / 15 FPS": (854, 480, 15),
    "480p / 16 FPS": (854, 480, 16),
    "480p / 24 FPS": (854, 480, 24),
    "720p / 24 FPS": (1280, 720, 24),
    "720p / 30 FPS": (1280, 720, 30),
    "1080p / 24 FPS": (1920, 1080, 24),
    "1080p / 30 FPS": (1920, 1080, 30),
}


def video_profile(architecture):
    return VIDEO_PROFILES.get(architecture)


def aligned_video_size(architecture, width, height):
    profile = video_profile(architecture)
    if profile is None:
        raise ValueError("Select a supported video preset.")
    multiple = profile.resolution_multiple
    dimensions = []
    for side in (width, height):
        if (not isfinite(side) or not 64 <= side <= MAX_SAFE_INTEGER
                or int(side) != side):
            raise ValueError("Invalid video dimensions.")
        aligned = max(64, round(side / multiple) * multiple)
        if aligned > MAX_SAFE_INTEGER:
            raise ValueError("Video dimensions cannot be represented exactly.")
        dimensions.append(aligned)
    return tuple(dimensions)


def video_setting_preset(architecture, name, width, height, seconds):
    """Keep clip duration and portrait/landscape orientation when applying."""
    w, h, fps = VIDEO_SETTING_PRESETS[name]
    if width < height:
        w, h = h, w
    w, h = aligned_video_size(architecture, w, h)
    frames = frames_from_duration(architecture, seconds, fps)
    return w, h, frames, fps, video_duration(architecture, frames, fps)


def video_default_fps(architecture, options):
    profile = video_profile(architecture)
    if profile is None:
        return 16
    return getattr(options, profile.fps_option, profile.default_fps) if profile.fps_option else profile.default_fps


def frame_range(architecture, cadence):
    """Mirror the existing shared preset slider lattice.

    Cadence is the configured frame-count step, not necessarily export FPS.
    LTX uses 8n+1 geometry; native Forge video currently exports at 16 FPS.
    """
    if not isfinite(cadence) or cadence <= 1 or int(cadence) != cadence:
        return None
    cadence = int(cadence)
    profile = video_profile(architecture)
    if profile is None:
        return 1, cadence * 15 + 1, cadence
    return profile.legacy_minimum, cadence * profile.legacy_duration + 1, profile.legacy_step or cadence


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


# The dedicated page follows the actual temporal compression lattice, not
# the legacy image-batch slider cadence or its convenience maximum.
VIDEO_GEOMETRY = {name: (profile.minimum, profile.step) for name, profile in VIDEO_PROFILES.items()}
# Gradio's numeric fields use JavaScript Number. Beyond this bound integer
# frame counts cannot be represented exactly; this is not a clip-length cap.
MAX_SAFE_INTEGER = 2**53 - 1
TEXT_TO_VIDEO = "Text to video"
IMAGE_TO_VIDEO = "Image to video"


def video_geometry(architecture):
    profile = video_profile(architecture)
    return (profile.minimum, profile.step) if profile is not None else VIDEO_GEOMETRY.get(architecture)


def legacy_video_controls(architecture, options):
    """Legacy image-tab controls are opt-in for actual video architectures.

    If the dedicated Video tab is explicitly hidden, retain the legacy
    route so an existing installation does not lose its generation UI.
    A custom image preset's FPS field alone does not make it a video model.
    """
    return video_geometry(architecture) is not None and (
        bool(getattr(options, "forge_legacy_video_controls", False))
        or "Video" in (getattr(options, "hidden_tabs", ()) or ())
    )


def image_tab_batch_size(architecture, options, value):
    # Wan still-image requests have exactly one temporal frame. Batch Count
    # remains available. Ignore hidden/stale frame values restored from old
    # UI configs, infotext or a saved browser workspace.
    profile = video_profile(architecture)
    if profile is not None and profile.native_image_tabs and not legacy_video_controls(architecture, options):
        return 1
    return value


def video_fps(architecture, fps):
    from math import isfinite
    try:
        value = float(fps)
        if not isfinite(value) or not 1 <= value <= MAX_SAFE_INTEGER or int(value) != value:
            raise ValueError
        profile = video_profile(architecture)
        if profile is not None and profile.max_fps is not None and value > profile.max_fps:
            raise ValueError
        return int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("FPS must be a positive integer within the selected video profile's limits.") from None


def align_video_frames(architecture, frames):
    geometry = video_geometry(architecture)
    if geometry is None:
        raise ValueError("Select a supported video preset.")
    minimum, step = geometry
    try:
        value = float(frames)
        if not isfinite(value) or not 0 < value <= MAX_SAFE_INTEGER:
            raise ValueError
        aligned = minimum + max(0, floor((value - minimum) / step + 0.5)) * step
        if aligned > MAX_SAFE_INTEGER:
            raise ValueError
        return aligned
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Frames must be positive, finite and exactly representable by the UI.") from None


def validate_video_frames(architecture, frames):
    value = align_video_frames(architecture, frames)
    if float(frames) != value:
        minimum, step = video_geometry(architecture)
        raise ValueError(f"Frames must be at least {minimum} and follow {minimum}+{step}n.")
    return value


def frames_from_duration(architecture, seconds, fps):
    rate = video_fps(architecture, fps)
    try:
        value = float(seconds)
        if not isfinite(value) or value <= 0:
            raise ValueError
        return align_video_frames(architecture, value * rate)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Duration must be positive and finite.") from None


def video_duration(architecture, frames, fps):
    return validate_video_frames(architecture, frames) / video_fps(architecture, fps)


def select_video_inputs(architecture, mode, first, last):
    """Inactive images never leak into T2V; I2V requires real conditioning."""
    if video_geometry(architecture) is None:
        raise ValueError("Select a supported video preset.")
    if mode == TEXT_TO_VIDEO:
        return None, None
    if mode != IMAGE_TO_VIDEO:
        raise ValueError("Select Text to video or Image to video.")
    profile = video_profile(architecture)
    if last is not None and (profile is None or not profile.last_frame):
        raise ValueError("The selected video pipeline does not support last-frame conditioning.")
    if first is None and last is None:
        raise ValueError("Add at least one frame for Image to video.")
    return first, last


def batch_slider_args(geometry, value):
    """Full slider schema for each preset transition, including cleared help."""
    if geometry is not None:
        minimum, maximum, step = geometry
        return dict(minimum=minimum, maximum=maximum, step=step, label="Frames",
                    info="Frame count, including the first frame. Use the duration field below or the dedicated Video tab.", value=value)
    # Gradio strips None-valued properties from gr.update, which would retain
    # the old frame-count help even when the label changes to Batch Size.
    return dict(minimum=1, maximum=8, step=1, label="Batch Size", info="", value=value)
