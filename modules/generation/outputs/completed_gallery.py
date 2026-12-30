"""Capability-scoped gallery of postprocessed images from completed batches.

Keep saved-file identities, not decoded pixels. Unsaved originals use a bounded
lossless PNG buffer; expired/evicted results never affect the final gallery.
"""
from collections import OrderedDict
from dataclasses import dataclass, field
import io
import os
import stat
from threading import BoundedSemaphore, RLock
from time import monotonic

from PIL import Image, PngImagePlugin

from modules.interface.ui_result_recovery import public_task

PAGE_SIZE = 12
MAX_PNG = 16 * 1024**2
MAX_PREVIEW_PIXELS = 32 * 1024**2


def identity(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


@dataclass(frozen=True)
class SavedFile:
    path: str
    stamp: tuple

    def open(self):
        stream = open(self.path, "rb")
        try:
            s = os.fstat(stream.fileno())
            if not stat.S_ISREG(s.st_mode) or identity(s) != self.stamp:
                raise OSError("Saved image changed")
            return stream
        except BaseException:
            stream.close()
            raise


class LimitedPNG(io.BytesIO):
    def write(self, data):
        if self.tell() + len(data) > MAX_PNG:
            raise ValueError("Completed image exceeds temporary buffer limit")
        return super().write(data)


def original_source(image, text):
    path = getattr(image, "already_saved_as", None)
    if isinstance(path, (str, os.PathLike)):
        try:
            path = os.path.abspath(path)
            s = os.stat(path)
            if stat.S_ISREG(s.st_mode):
                return SavedFile(path, identity(s)), None
        except OSError:
            pass
    try:
        metadata = PngImagePlugin.PngInfo()
        if text:
            metadata.add_text("parameters", text)
        with LimitedPNG() as buffer:
            image.save(buffer, format="PNG", pnginfo=metadata, compress_level=1)
            return None, buffer.getvalue()
    except (OSError, ValueError, TypeError):
        return None, None


@dataclass(frozen=True)
class Entry:
    id: int
    ordinal: int
    seed: str
    infotext: str
    width: int
    height: int
    saved: SavedFile | None
    png: bytes | None

    @property
    def cost(self):
        return 256 + len(self.seed.encode("utf-8")) + len(self.infotext.encode("utf-8")) + (len(self.saved.path.encode("utf-8")) if self.saved else 0) + len(self.png or b"")

    def metadata(self):
        return dict(id=self.id, ordinal=self.ordinal, seed=self.seed, infotext=self.infotext,
                    width = self.width, height=self.height, available=self.saved is not None or self.png is not None,
                    saved = self.saved is not None)

    def open(self):
        if self.saved is not None:
            return self.saved.open()
        if self.png is not None:
            return io.BytesIO(self.png)
        raise OSError("Completed image is unavailable")

    @property
    def extension(self):
        ext = os.path.splitext(self.saved.path)[1].lower() if self.saved else ".png"
        return ext if ext in (".png", ".jpg", ".jpeg", ".webp", ".avif", ".jxl", ".heif", ".tif", ".tiff", ".bmp", ".gif") else ".image"


@dataclass
class Job:
    tab: str
    task: str
    entries: OrderedDict = field(default_factory=OrderedDict)
    used: int = 0
    total: int = 0
    expected: int | None = None
    attempt: int = 0
    revision: int = 0
    next_id: int = 0
    enabled: bool = False
    expiry: float | None = None

    def summary(self):
        return dict(completed=self.total, expected=self.expected, retained=len(self.entries),
                    attempt = self.attempt, revision=self.revision, finished=self.expiry is not None)


class CompletedGallery:
    def __init__(self, *, budget=32 * 1024**2, limit=4096, jobs=3, ttl=1800, clock=monotonic):
        self.budget, self.limit, self.job_limit, self.ttl, self.clock = budget, limit, jobs, ttl, clock
        self.lock = RLock()
        self.jobs = OrderedDict()
        self.active = None

    def prune(self):
        now = self.clock()
        for token, job in list(self.jobs.items()):
            if job.expiry is not None and job.expiry <= now:
                del self.jobs[token]
        while len(self.jobs) > self.job_limit:
            token = next((key for key in self.jobs if key != self.active), None)
            if token is None:
                break
            del self.jobs[token]

    def start(self, token, tab):
        task = public_task(token)
        if task is None or tab not in ("txt2img", "img2img"):
            return
        with self.lock:
            self.active = token
            self.jobs[token] = Job(tab, task)
            self.prune()

    def finish(self, token, *, ttl=None):
        with self.lock:
            job = self.jobs.get(token)
            if job is not None:
                job.expiry = self.clock() + (self.ttl if ttl is None else ttl)
                job.revision += 1
                if not job.enabled:
                    del self.jobs[token]
            if self.active == token:
                self.active = None
            self.prune()

    def _active_job(self, task):
        job = self.jobs.get(self.active)
        return job if job is not None and job.task == task else None

    def begin_attempt(self, task):
        """A native invocation can be repeated by the main-thread OOM retry."""
        with self.lock:
            job = self._active_job(task)
            if job is not None:
                job.entries.clear()
                job.used = job.total = 0
                # Keep a previously admitted ledger visible as an empty new
                # attempt immediately; do not show old results during retry.
                job.attempt += 1
                job.revision += 1
                # IDs never restart; delayed media requests cannot read a
                # different image from the second attempt.

    def enable(self, task, expected, infinite=False):
        with self.lock:
            job = self._active_job(task)
            if job is None or job.attempt == 0 or (not infinite and expected < 2):
                return False
            job.enabled = True
            job.expected = None if infinite else max(expected, job.expected or 0)
            return True

    def publish(self, task, image, seed, text):
        with self.lock:
            job = self._active_job(task)
            if job is None or not job.enabled:
                return False
            attempt = job.attempt
        # Encoding an unsaved original must not hold the metadata lock.
        text = str(text)
        if len(text.encode("utf-8")) > 65536:
            text = text.encode("utf-8")[:65500].decode("utf-8", errors="ignore") + "\n[Parameters truncated]"
        saved, png = original_source(image, text)
        with self.lock:
            if self._active_job(task) is not job or job.attempt != attempt or not job.enabled:
                return False
            job.total += 1
            job.next_id += 1
            job.revision += 1
            entry = Entry(job.next_id, job.total, str(seed)[:128], text, image.width, image.height, saved, png)
            if entry.cost > self.budget:
                return False
            while job.entries and (len(job.entries) >= self.limit or job.used + entry.cost > self.budget):
                _, old = job.entries.popitem(last=False)
                job.used -= old.cost
            job.entries[entry.id] = entry
            job.used += entry.cost
            return saved is not None or png is not None

    def _authorized(self, token, tab):
        self.prune()
        job = self.jobs.get(token)
        return job if job is not None and job.tab == tab and job.enabled else None

    def summary(self, token, tab):
        with self.lock:
            job = self._authorized(token, tab)
            return job.summary() if job is not None else None

    def page(self, token, tab, page):
        with self.lock:
            job = self._authorized(token, tab)
            if job is None:
                return None
            pages = max(1, (len(job.entries) + PAGE_SIZE - 1) // PAGE_SIZE)
            page = pages - 1 if page < 0 else min(page, pages - 1)
            from itertools import islice
            entries = list(islice(job.entries.values(), page * PAGE_SIZE, (page + 1) * PAGE_SIZE))
            return {**job.summary(), "page": page, "pages": pages, "entries": [entry.metadata() for entry in entries]}

    def get(self, token, tab, image_id):
        with self.lock:
            job = self._authorized(token, tab)
            return job.entries.get(image_id) if job is not None else None


gallery = CompletedGallery()
thumbnail_slots = BoundedSemaphore(2)
_thumbnail_lock = RLock()
_thumbnail_cache = OrderedDict()
_thumbnail_bytes = 0
_THUMBNAIL_BUDGET = 8 * 1024**2


def cached_thumbnail(entry):
    with _thumbnail_lock:
        cached = _thumbnail_cache.get(id(entry))
        if cached is None or cached[0]() is not entry:
            return None
        _thumbnail_cache.move_to_end(id(entry))
        data = cached[1]
    # Keep the same saved-file validation as a fresh decode.
    with entry.open():
        pass
    return data


def thumbnail(entry):
    """Decode at most two moderately sized originals concurrently."""
    global _thumbnail_bytes
    # Cache by object identity; retain no original PNG payload in the key.
    # Saved files must still pass the original open/identity check on hits.
    import weakref

    key = id(entry)
    with entry.open() as source:
        with _thumbnail_lock:
            cached = _thumbnail_cache.get(key)
            if cached is not None and cached[0]() is entry:
                _thumbnail_cache.move_to_end(key)
                return cached[1]
        with Image.open(source) as image:
            if image.width * image.height > MAX_PREVIEW_PIXELS:
                raise ValueError("Original exceeds thumbnail decode limit")
            image.thumbnail((384, 384), Image.Resampling.BILINEAR)
            with io.BytesIO() as output:
                image.convert("RGB").save(output, format="JPEG", quality=78)
                data = output.getvalue()
    with _thumbnail_lock:
        old = _thumbnail_cache.pop(key, None)
        if old is not None:
            _thumbnail_bytes -= len(old[1])
        if len(data) <= _THUMBNAIL_BUDGET:
            while _thumbnail_cache and (_thumbnail_bytes + len(data) > _THUMBNAIL_BUDGET or len(_thumbnail_cache) >= 256):
                _, (_, payload) = _thumbnail_cache.popitem(last=False)
                _thumbnail_bytes -= len(payload)
            _thumbnail_cache[key] = (weakref.ref(entry), data)
            _thumbnail_bytes += len(data)
    return data


MAX_VIEW_BYTES = 64 * 1024**2
_BROWSER_FORMATS = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp",
                    "AVIF": "image/avif", "GIF": "image/gif", "BMP": "image/bmp"}


def _check_pixels(image):
    if image.width * image.height > MAX_PREVIEW_PIXELS:
        raise ValueError("Completed image exceeds the interactive decode limit")


def full_view(entry):
    """Return (stream, MIME, size), preserving native browser image bytes."""
    size = entry.saved.stamp[2] if entry.saved else len(entry.png or b"")
    if size <= 0 or size > MAX_VIEW_BYTES:
        raise ValueError("Completed original exceeds interactive view limit")
    with entry.open() as source, Image.open(source) as image:
        _check_pixels(image)
        mime = _BROWSER_FORMATS.get(image.format)
        if mime is None:
            # Lossless view for formats such as TIFF; download remains original.
            with LimitedPNG() as output:
                image.convert("RGBA" if "A" in image.getbands() else "RGB").save(output, format="PNG", compress_level=1)
                data = output.getvalue()
            return io.BytesIO(data), "image/png", len(data)
    return entry.open(), mime, size


def selected_entry(raw, tab, *, cache=None):
    """Resolve only a private capability, source tab and stable ledger ID."""
    import json
    if cache is None:
        cache = gallery
    if not isinstance(raw, str) or len(raw) > 512:
        return None
    try:
        request = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if (not isinstance(request, dict) or set(request) != {"token", "image_id"}
            or not isinstance(request["token"], str) or public_task(request["token"]) is None
            or type(request["image_id"]) is not int or request["image_id"] <= 0):
        return None
    return cache.get(request["token"], tab, request["image_id"])


def decode_selected(entry):
    if entry is None:
        raise ValueError("Completed image is no longer available")
    with entry.open() as source, Image.open(source) as image:
        _check_pixels(image)
        result = image.copy() if image.mode in ("RGB", "RGBA") else image.convert("RGB")
        result.info["parameters"] = entry.infotext
        return result
