"""Request-owned, bounded RGB PNG writer with main-thread naming."""
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import os
import tempfile


_MAX_PENDING = 2
_MAX_INFLIGHT = 32 * 1024**2


class BulkSaver:
    def __init__(self):
        self.executor = None
        self.pending = deque()
        self.pending_bytes = 0
        self.sequence = OrderedDict()

    def _finish_oldest(self):
        future, image, filename, size = self.pending.popleft()
        self.pending_bytes -= size
        # Failed worker results must never be reported as saved.
        future.result()
        image.already_saved_as = filename

    def flush(self):
        while self.pending:
            self._finish_oldest()

    def has_pending(self, filename):
        target = os.path.normcase(os.path.realpath(filename))
        return any(os.path.normcase(os.path.realpath(path)) == target for _, _, path, _ in self.pending)

    def next_sequence(self, path, basename, scan):
        key = (os.path.abspath(path), basename)
        value = self.sequence.pop(key, None)
        if value is None:
            value = scan()
        self.sequence[key] = value + 1
        while len(self.sequence) > 32:
            self.sequence.popitem(last=False)
        return value

    def note_sequence(self, path, basename, number):
        key = (os.path.abspath(path), basename)
        if key in self.sequence:
            self.sequence[key] = max(self.sequence[key], number + 1)

    def submit_png(self, image, filename, info, quality):
        # A bounded second image may overlap CPU PNG encoding with the next
        # sample; high-resolution images retain single-slot behavior.
        size = image.width * image.height * 4
        # Preserve submission order for aliased destinations and retire
        # completed snapshots before allocating another one.
        while self.pending and self.pending[0][0].done():
            self._finish_oldest()
        if self.has_pending(filename):
            self.flush()
        while self.pending and (len(self.pending) >= _MAX_PENDING
                                or self.pending_bytes + size > _MAX_INFLIGHT):
            self._finish_oldest()
        snapshot = image.copy()
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="forge-png")
        try:
            future = self.executor.submit(_write_png, snapshot, filename, info, quality)
        except BaseException:
            snapshot.close()
            raise
        self.pending.append((future, image, filename, size))
        self.pending_bytes += size

    def close(self):
        try:
            self.flush()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True)
                self.executor = None
            self.pending.clear()
            self.pending_bytes = 0
            self.sequence.clear()


def _write_png(image, filename, info, quality):
    from PIL import PngImagePlugin
    data = None
    if info is not None:
        data = PngImagePlugin.PngInfo()
        for key, value in info:
            data.add_text(key, value)
    temp = None
    try:
        fd, temp = tempfile.mkstemp(prefix=".forge-png-", suffix=".tmp", dir=os.path.dirname(filename))
        os.close(fd)
        image.save(temp, format="PNG", quality=quality, pnginfo=data)
        os.replace(temp, filename)
    finally:
        image.close()  # Only the copy; the gallery retains the original.
        if temp is not None and os.path.exists(temp):
            os.unlink(temp)
