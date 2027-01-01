"""Model-neutral section geometry, in output-frame coordinates."""
from dataclasses import dataclass
from hashlib import blake2b


def integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class VideoRequest:
    frames: int
    width: int
    height: int
    fps: int
    seed: int

    def __post_init__(self):
        for name in ("frames", "width", "height", "fps"):
            integer(getattr(self, name), name)
        integer(self.seed, "seed", 0)

    @property
    def frame_shape(self):
        return self.height, self.width, 3

    @property
    def frame_bytes(self):
        return self.height * self.width * 3


@dataclass(frozen=True)
class SectionPolicy:
    """Adapter-selected capacity; context is not part of the new output."""
    new_frames: int
    context_frames: int = 0
    direction: str = "forward"
    context_bytes_per_section: int = 0

    def __post_init__(self):
        integer(self.new_frames, "new_frames")
        integer(self.context_frames, "context_frames", 0)
        integer(self.context_bytes_per_section, "context_bytes_per_section", 0)
        if self.direction not in ("forward", "backward"):
            raise ValueError("Invalid section direction")


@dataclass(frozen=True)
class Section:
    index: int
    start: int
    stop: int
    context_start: int
    context_stop: int
    seed: int

    @property
    def frames(self):
        return self.stop - self.start


@dataclass(frozen=True)
class Plan:
    request: VideoRequest
    policy: SectionPolicy

    @property
    def count(self):
        return (self.request.frames + self.policy.new_frames - 1) // self.policy.new_frames

    def section(self, index):
        if type(index) is not int or not 0 <= index < self.count:
            raise IndexError("Section index out of range")
        total, size = self.request.frames, self.policy.new_frames
        if self.policy.direction == "forward":
            start = index * size
            stop = min(total, start + size)
            left, right = max(0, start - self.policy.context_frames), start
        else:
            stop = total - index * size
            start = max(0, stop - size)
            left, right = stop, min(total, stop + self.policy.context_frames)
        # Independent of Python's randomized hash and the global torch RNG.
        key = f"forge-progressive-v1:{self.request.seed}:{self.policy.direction}:{start}:{stop}"
        seed = int.from_bytes(blake2b(key.encode(), digest_size=8).digest(), "little") & ((1 << 63) - 1)
        return Section(index, start, stop, left, right, seed)

    def __iter__(self):
        for index in range(self.count):
            yield self.section(index)

    def location(self, frame):
        """Return generation-section index and append-file record index."""
        total, size = self.request.frames, self.policy.new_frames
        if type(frame) is not int or not 0 <= frame < total:
            raise IndexError("Frame index out of range")
        if self.policy.direction == "forward":
            return frame // size, frame
        index = (total - 1 - frame) // size
        stop = total - index * size
        start = max(0, stop - size)
        return index, total - stop + frame - start
