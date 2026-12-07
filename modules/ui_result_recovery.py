"""Bounded, task-capability-scoped recovery of completed UI results."""
from collections import OrderedDict
import os
import re
import sys
from threading import RLock
from time import monotonic

from PIL import Image

_TOKEN = re.compile(r"task\(([0-9a-f]{32})\.([0-9a-f]{32})\)")
_TABS = {"txt2img", "img2img"}


def public_task(token):
    match = _TOKEN.fullmatch(token) if isinstance(token, str) else None
    return f"task({match[1]})" if match else None


def result_size(value, limit):
    """Conservative CPU payload estimate; decline unknown object types."""
    seen = set()
    used = 0

    def visit(item, depth=0):
        nonlocal used
        if depth > 16:
            return False
        if id(item) in seen:
            return True
        seen.add(id(item))
        used += sys.getsizeof(item)
        if used > limit:
            return False
        if isinstance(item, Image.Image):
            # Pillow RGB commonly occupies 4 bytes/pixel internally.
            used += item.width * item.height * max(4, len(item.getbands()) * (2 if item.mode == "I;16" else 1))
            return used <= limit and visit(item.info, depth + 1)
        if type(item) in (str, bytes, int, float, bool, type(None)):
            return True
        if isinstance(item, os.PathLike):
            return visit(os.fspath(item), depth + 1)
        if type(item) in (list, tuple):
            return all(visit(v, depth + 1) for v in item)
        if type(item) is dict:
            return all(type(k) is str and visit(k, depth + 1) and visit(v, depth + 1)
                       for k, v in item.items())
        return False

    try:
        return used if visit(value) else None
    except Exception:
        return None


def receipt(result, token, kind):
    """Keep the existing five-component Gradio output contract."""
    if public_task(token) is None or kind not in ("normal", "restore", "unavailable"):
        raise ValueError("Invalid result receipt")
    log = result[-1]
    if not isinstance(log, str):
        return tuple(result)
    # Tokens contain only fixed-format hexadecimal data and parentheses.
    return (*result[:-1], log + f'<span hidden data-forge-result="{kind}:{token}"></span>')


class ResultCache:
    def __init__(self, budget=256 * 1024**2, limit=8, ttl=1800, clock=monotonic):
        self.budget, self.limit, self.ttl, self.clock = budget, limit, ttl, clock
        self.lock = RLock()
        self.pending = {}
        self.entries = OrderedDict()
        self.used = 0

    def _remove(self, token):
        self.used -= self.entries.pop(token)[3]

    def _prune(self):
        now = self.clock()
        for token, (_, expiry, _, _) in list(self.entries.items()):
            if expiry <= now:
                self._remove(token)

    def begin(self, token, tab):
        if public_task(token) is None or tab not in _TABS:
            return False
        with self.lock:
            self._prune()
            if token in self.pending or token in self.entries or len(self.pending) >= 64:
                return False
            self.pending[token] = tab
            return True

    def finish(self, token, tab, result):
        size = result_size(result, self.budget) if result is not None else None
        with self.lock:
            if self.pending.get(token) != tab:
                return
            self.pending.pop(token)
            self._prune()
            # Do not pin a huge gallery or an unknown extension-owned object.
            if size is None:
                result, size = None, 0
            while self.entries and (len(self.entries) >= self.limit or self.used + size > self.budget):
                self._remove(next(iter(self.entries)))
            self.entries[token] = (tab, self.clock() + self.ttl, result, size)
            self.used += size

    def status(self, token, tab):
        if public_task(token) is None or tab not in _TABS:
            return "unknown"
        with self.lock:
            self._prune()
            if self.pending.get(token) == tab:
                return "pending"
            entry = self.entries.get(token)
            if entry is None or entry[0] != tab:
                return "unknown"
            return "ready" if entry[2] is not None else "unavailable"

    def get(self, token, tab):
        with self.lock:
            if self.status(token, tab) != "ready":
                return None
            return self.entries[token][2]


results = ResultCache()
