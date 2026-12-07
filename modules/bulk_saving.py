"""Request-owned, one-pending RGB PNG writer with main-thread naming."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import os
import tempfile


class BulkSaver:
    def __init__(self):
        self.executor = None
        self.pending = None
        self.sequence = OrderedDict()

    def flush(self):
        if self.pending is not None:
            future, image, filename = self.pending
            self.pending = None
            future.result()
            image.already_saved_as = filename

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
        self.flush()
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="forge-png")
        snapshot = image.copy()
        future = self.executor.submit(_write_png, snapshot, filename, info, quality)
        self.pending = future, image, filename

    def close(self):
        try:
            self.flush()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True)
                self.executor = None
            self.sequence.clear()


def _write_png(image, filename, info, quality):
    from PIL import PngImagePlugin
    data = None
    if info is not None:
        data = PngImagePlugin.PngInfo()
        for key, value in info:
            data.add_text(key, value)
    fd, temp = tempfile.mkstemp(prefix=".forge-png-", suffix=".tmp", dir=os.path.dirname(filename))
    os.close(fd)
    try:
        image.save(temp, format="PNG", quality=quality, pnginfo=data)
        os.replace(temp, filename)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
