"""Bounded encoded-preview cache, independent of GPU generation state."""
from collections import OrderedDict
from threading import Lock, RLock
import io

from PIL import Image


class PreviewCache:
    def __init__(self, budget=8 * 1024**2, limit=6):
        self.budget, self.limit = budget, limit
        self.lock = RLock()
        self.encode_lock = Lock()
        self.epoch = 0
        self.entries = OrderedDict()
        self.used = 0
        self.task = None

    def clear(self, task=None):
        with self.lock:
            self.entries.clear()
            self.used = 0
            self.task = task
            self.epoch += 1

    def encode(self, task, frame, image, fmt, side=None, *, wait=True):
        # The caller captured the image and frame ID together. Keep only
        # encoded bytes, not PIL images or GPU tensors.
        key = (frame, fmt, side)
        # Cached responses must not wait for a different preview to encode.
        with self.lock:
            if self.task != task:
                return None
            epoch = self.epoch
            value = self.entries.get(key)
            if value is not None:
                self.entries.move_to_end(key)
                return value

        # Serialize only cache misses. A task transition may occur while
        # waiting, including reuse of a legacy task ID.
        if not self.encode_lock.acquire(blocking=wait):
            return None
        try:
            with self.lock:
                if self.task != task or self.epoch != epoch:
                    return None
                value = self.entries.get(key)
                if value is not None:
                    self.entries.move_to_end(key)
                    return value
            if side is not None:
                if side not in (384, 512, 768):
                    raise ValueError("Unsupported preview size")
                width, height = image.size
                scale = min(1.0, side / max(width, height))
                if scale < 1:
                    image = image.resize((max(1, int(width * scale)), max(1, int(height * scale))),
                                         Image.Resampling.BILINEAR)
                # Mobile preview is a small static frame; the final generated
                # video/image and desktop animated preview are unaffected.
                image = image.convert("RGB")
                fmt, kwargs = "jpeg", {"quality": 76, "optimize": False}
            elif getattr(image, "is_animated", False):
                fmt, kwargs = "gif", {"save_all": True, "loop": 0}
            elif fmt == "png":
                kwargs = {"optimize": True} if max(image.size) <= 256 else {"optimize": False, "compress_level": 1}
            else:
                image = image.convert("RGB")
                kwargs = {}
            output = io.BytesIO()
            image.save(output, format=fmt, **kwargs)
            value = (fmt, output.getvalue())
            size = len(value[1])
            with self.lock:
                if self.epoch != epoch or self.task != task:
                    return None
                if size <= self.budget:
                    while self.entries and (len(self.entries) >= self.limit or self.used + size > self.budget):
                        _, old = self.entries.popitem(last=False)
                        self.used -= len(old[1])
                    self.entries[key] = value
                    self.used += size
                return value
        finally:
            self.encode_lock.release()


previews = PreviewCache()
