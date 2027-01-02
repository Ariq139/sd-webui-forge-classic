"""Bounded, task-capability-scoped recovery of completed UI results."""
from collections import OrderedDict
from dataclasses import dataclass
from html.parser import HTMLParser
from secrets import token_hex
import os
import re
import stat
import sys
from threading import RLock
from time import monotonic

from PIL import Image

_TOKEN = re.compile(r"task\(([0-9a-f]{32})\.([0-9a-f]{32})(?:\.[mpf])?\)")
_TABS = {"txt2img", "img2img"}
DEFAULT_RECOVERY_MINUTES = 180
NO_SUBMIT = "forge-workspace-no-submit"


def recovery_ttl(minutes):
    # Keep malformed settings from invalidating a completed job.
    if type(minutes) not in (int, float) or not 5 <= minutes <= 1440:
        minutes = DEFAULT_RECOVERY_MINUTES
    return int(minutes * 60)


def public_task(token):
    match = _TOKEN.fullmatch(token) if isinstance(token, str) else None
    return f"task({match[1]})" if match else None


def reserved_task_id(value):
    """Private UI capability and public-ID namespace; never use for legacy jobs."""
    return isinstance(value, str) and (re.fullmatch(r"task\([0-9a-f]{32}\)", value) is not None
                                       or public_task(value) is not None)


@dataclass(frozen=True)
class SavedImage:
    path: str
    size: int
    mtime_ns: int
    width: int = 0
    height: int = 0
    device: int | None = None
    inode: int | None = None

    def unchanged(self):
        try:
            stat = os.stat(self.path)
            return ((stat.st_size, stat.st_mtime_ns) == (self.size, self.mtime_ns)
                    and (self.device is None or stat.st_dev == self.device)
                    and (self.inode is None or stat.st_ino == self.inode))
        except OSError:
            return False


def compact_gallery(value):
    """Use the same saved image as Forge's normal Gradio file-cache override."""
    if isinstance(value, Image.Image):
        reference = getattr(value, "_forge_saved_reference", None)
        if isinstance(reference, SavedImage):
            if reference.unchanged():
                return reference
            del value._forge_saved_reference
            if hasattr(value, "already_saved_as"):
                del value.already_saved_as
            return value
        path = getattr(value, "already_saved_as", None)
        if isinstance(path, (str, os.PathLike)):
            try:
                path = os.path.abspath(path)
                info = os.stat(path)
                if stat.S_ISREG(info.st_mode):
                    return SavedImage(path, info.st_size, info.st_mtime_ns, value.width, value.height, info.st_dev, info.st_ino)
            except OSError:
                pass
        return value
    if type(value) is list:
        return [compact_gallery(v) for v in value]
    if type(value) is tuple:
        return tuple(compact_gallery(v) for v in value)
    if type(value) is dict and "value" in value:
        return {**value, "value": compact_gallery(value["value"])}
    return value


def restore_gallery(value):
    if isinstance(value, SavedImage):
        if not value.unchanged():
            raise FileNotFoundError("Saved generation image was removed or overwritten")
        return value.path
    if type(value) is list:
        return [restore_gallery(v) for v in value]
    if type(value) is tuple:
        return tuple(restore_gallery(v) for v in value)
    if type(value) is dict and "value" in value:
        return {**value, "value": restore_gallery(value["value"])}
    return value


class _StatsText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def stats_text(result):
    """Extract only server-appended performance text for the small status response."""
    if not isinstance(result, (tuple, list)) or not result or not isinstance(result[-1], str):
        return ""
    marker = "<div class='performance'>"
    offset = result[-1].rfind(marker)
    if offset == -1:
        return ""
    parser = _StatsText()
    parser.feed(result[-1][offset:offset + 8192])
    return " ".join(" ".join(parser.parts).split())[:2048]


def stats_only(result):
    if not isinstance(result, (list, tuple)) or len(result) != 5 or not isinstance(result[-1], str):
        return None
    log = result[-1]
    if len(log.encode("utf-8")) > 256 * 1024:
        from html import escape
        log = "<p>" + escape(stats_text(result)) + "</p>"
    # A delayed partial response must never erase a successfully delivered
    # gallery. Skip all media/metadata updates and warn about possible staleness.
    return (*({"__type__": "update"} for _ in range(4)),
            log + "<p>Gallery recovery is unavailable; displayed images may be older. Check saved output files.</p>")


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
            used += item.width * item.height * max(4, len(item.getbands()) * (2 if item.mode == "I;16" else 1)) * max(1, getattr(item, "n_frames", 1))
            return used <= limit and visit(item.info, depth + 1)
        if type(item) in (str, bytes, int, float, bool, type(None)):
            return True
        if isinstance(item, SavedImage):
            return visit(item.path, depth + 1)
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


def resolve_delivery_gallery(result):
    if not isinstance(result, (tuple, list)) or len(result) != 5:
        return result, "normal"
    try:
        return (restore_gallery(result[0]), *result[1:]), "normal"
    except FileNotFoundError:
        partial = stats_only(result)
        return (partial if partial is not None else result), "partial"


def receipt(result, token, kind, page=None, *, layout=None):
    """Keep the existing five-component Gradio output contract."""
    if public_task(token) is None or kind not in ("normal", "restore", "partial", "unavailable"):
        raise ValueError("Invalid result receipt")
    log = result[-1]
    if not isinstance(log, str):
        return tuple(result)
    # Tokens contain only fixed-format hexadecimal data and parentheses.
    attrs = ""
    if page is not None:
        attrs = f' data-forge-page="{page["page"]}" data-forge-pages="{page["pages"]}" data-forge-total="{page["total"]}"'
    if layout in ("full", "paged"):
        attrs += f' data-forge-layout="{layout}"'
    return (*result[:-1], log + f'<span hidden data-forge-result="{kind}:{token}:{token_hex(4)}"{attrs}></span>')


class ResultCache:
    def __init__(self, budget=256 * 1024**2, limit=8, ttl=1800, clock=monotonic):
        self.budget, self.limit, self.ttl, self.clock = budget, limit, ttl, clock
        self.lock = RLock()
        self.pending = {}
        self.entries = OrderedDict()
        self.statistics = OrderedDict()
        # Lightweight tombstones outlive media eviction. A late duplicate
        # submit is never a new generation while its ID is remembered.
        self.seen = OrderedDict()
        self.used = 0

    def _remove(self, token):
        self.used -= self.entries.pop(token)[3]

    def _prune(self):
        now = self.clock()
        for token, (_, expiry, _, _, _) in list(self.entries.items()):
            if expiry <= now:
                self._remove(token)
        for token, (_, expiry, _) in list(self.statistics.items()):
            if expiry <= now:
                del self.statistics[token]

    def begin(self, token, tab):
        if public_task(token) is None or tab not in _TABS:
            return False
        with self.lock:
            self._prune()
            if token in self.pending or token in self.entries or token in self.statistics or token in self.seen or len(self.pending) >= 64:
                return False
            # A forged token with the same public ID must not claim an
            # active, queued or recently completed task's progress namespace.
            task = public_task(token)
            if any(public_task(other) == task for records in
                   (self.pending, self.entries, self.statistics, self.seen) for other in records):
                return False
            self.pending[token] = tab
            return True

    def finish(self, token, tab, result, *, ttl=None):
        with self.lock:
            if self.pending.get(token) != tab:
                return
        stats = stats_text(result)
        partial = False
        if isinstance(result, (list, tuple)) and len(result) == 5:
            try:
                result = (compact_gallery(result[0]), *result[1:])
            except Exception:
                # An extension-owned gallery must not defeat the separate
                # performance report or ordinary response.
                result = stats_only(result)
                partial = result is not None
        size = result_size(result, self.budget) if result is not None else None
        if size is None and result is not None:
            result = stats_only(result)
            size = result_size(result, self.budget) if result is not None else None
            partial = size is not None
        with self.lock:
            if self.pending.get(token) != tab:
                return
            self.pending.pop(token)
            self.seen[token] = None
            while len(self.seen) > 1024:
                self.seen.popitem(last=False)
            self._prune()
            # Do not pin a huge gallery or an unknown extension-owned object.
            if size is None:
                result, size = None, 0
            while self.entries and (len(self.entries) >= self.limit or self.used + size > self.budget):
                self._remove(next(iter(self.entries)))
            expiry = self.clock() + (self.ttl if ttl is None else ttl)
            self.entries[token] = (tab, expiry, result, size, partial)
            self.used += size
            self.statistics[token] = (tab, expiry, stats)
            while len(self.statistics) > 32:
                self.statistics.popitem(last=False)

    def status(self, token, tab):
        if public_task(token) is None or tab not in _TABS:
            return "unknown"
        with self.lock:
            self._prune()
            if self.pending.get(token) == tab:
                return "pending"
            entry = self.entries.get(token)
            if entry is None or entry[0] != tab:
                stats = self.statistics.get(token)
                return "partial" if stats is not None and stats[0] == tab and stats[2] else "unknown"
            return ("partial" if entry[4] else "ready") if entry[2] is not None else "unavailable"

    def get_stats(self, token, tab):
        with self.lock:
            self._prune()
            item = self.statistics.get(token)
            return item[2] if item is not None and item[0] == tab else ""

    def replay(self, token, tab, page=None):
        with self.lock:
            status = self.status(token, tab)
            if status not in ("ready", "partial"):
                return status, None
            entry = self.entries.get(token)
            result = entry[2] if entry is not None and entry[0] == tab else None
            stats = self.get_stats(token, tab)
        if result is None:
            from html import escape
            return "partial", stats_only(([], None, "", "", "<p>" + escape(stats) + "</p>"))
        if len(result) != 5:
            return status, result
        try:
            if page is not None and status == "ready":
                from modules.generation.outputs.mobile_gallery import page_result
                result, _ = page_result(result, page)
            return status, (restore_gallery(result[0]), *result[1:])
        except FileNotFoundError:
            return "partial", stats_only(result)

    def get(self, token, tab):
        return self.replay(token, tab)[1]


results = ResultCache()


# Video histories retain only server-issued file receipts. The browser never
# supplies a filesystem path to replay. As with image recovery, these
# capabilities expire and are invalidated by a server restart.
_VIDEO_HISTORY_LIMIT = 256
_video_history = OrderedDict()
_video_history_lock = RLock()


def _prune_video_history():
    now = monotonic()
    for token, (_, expires) in tuple(_video_history.items()):
        if expires <= now:
            _video_history.pop(token, None)


def remember_video(path, *, ttl):
    try:
        path = os.path.realpath(os.fspath(path))
        info = os.stat(path)
        if (os.path.splitext(path)[1].lower() not in (".mp4", ".mkv")
                or not stat.S_ISREG(info.st_mode) or info.st_size <= 0):
            return None
        saved = SavedImage(path, info.st_size, info.st_mtime_ns,
                           device=info.st_dev, inode=info.st_ino)
    except (OSError, TypeError, ValueError):
        return None
    with _video_history_lock:
        _prune_video_history()
        while len(_video_history) >= _VIDEO_HISTORY_LIMIT:
            _video_history.popitem(last=False)
        token = token_hex(16)
        _video_history[token] = saved, monotonic() + ttl
        return token


def recover_video(token):
    if not isinstance(token, str) or re.fullmatch(r"[0-9a-f]{32}", token) is None:
        return None
    with _video_history_lock:
        _prune_video_history()
        entry = _video_history.get(token)
    if entry is None:
        return None
    saved = entry[0]
    try:
        if (os.path.realpath(saved.path) == saved.path
                and stat.S_ISREG(os.stat(saved.path).st_mode) and saved.unchanged()):
            return saved.path
    except OSError:
        pass
    return None

