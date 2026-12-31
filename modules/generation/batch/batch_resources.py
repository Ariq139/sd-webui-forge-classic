"""Bounded bulk generation helpers; native image result order stays explicit."""
from contextlib import contextmanager
from contextvars import ContextVar
from collections import OrderedDict

_BULK = ContextVar("forge_bulk_request", default=None)


def image_bytes(image):
    # Pillow commonly stores RGB in four bytes per pixel internally.
    return image.width * image.height * max(4, len(image.getbands()) * (2 if image.mode == "I;16" else 1))


def trim_saved_prefix(images, infotexts, budget):
    """Keep a contiguous prefix. Call only after every removed image was saved."""
    total = kept = 0
    for image in images:
        size = image_bytes(image)
        if total + size > budget:
            break
        total += size
        kept += 1
    removed = len(images) - kept
    del images[kept:]
    del infotexts[kept:]
    return removed


def grid_pages(images, budget, max_side=16383):
    """Conservative worst-case area including an incomplete last grid row."""
    page = []
    width = height = 0
    for image in images:
        w, h = max(width, image.width), max(height, image.height)
        count = len(page) + 1
        if page and (8 * count * w * h > budget or count * max(w, h) > max_side):
            yield page
            page, width, height = [], 0, 0
        if 4 * image.width * image.height > budget or max(image.size) > max_side:
            continue
        page.append(image)
        width, height = max(width, image.width), max(height, image.height)
    if page:
        yield page


def split_microbatches(groups, maximum):
    if maximum < 1:
        raise ValueError("microbatch limit must be positive")
    return [group[start:start + maximum] for group in groups
            for start in range(0, len(group), maximum)]


def choose_microbatch(requested, estimate, available):
    """Choose the largest estimated feasible size, never increase the batch."""
    if requested <= 1:
        return requested
    low, high = 1, requested
    while low < high:
        middle = (low + high + 1) // 2
        if estimate(middle) <= available:
            low = middle
        else:
            high = middle - 1
    return low


class ByteLRU:
    """Bound the actual retained payload; no eviction callback can retain it."""
    def __init__(self, budget, limit):
        self.budget, self.limit = budget, limit
        self.entries = OrderedDict()
        self.used = 0

    def get(self, key):
        entry = self.entries.pop(key, None)
        if entry is None:
            return None
        self.entries[key] = entry
        return entry[1]

    def trim(self, budget):
        self.budget = max(0, budget)
        while self.entries and self.used > self.budget:
            _, (cost, _) = self.entries.popitem(last=False)
            self.used -= cost

    def put(self, key, value, size):
        if size <= 0 or size > self.budget or self.limit is not None and self.limit < 1:
            return False
        old = self.entries.pop(key, None)
        if old is not None:
            self.used -= old[0]
        while self.entries and (self.used + size > self.budget or
                self.limit is not None and len(self.entries) >= self.limit):
            _, (cost, _) = self.entries.popitem(last=False)
            self.used -= cost
        self.entries[key] = size, value
        self.used += size
        return True

    def clear(self):
        self.entries.clear()
        self.used = 0


def keep_idle_allocator(free_driver, requested, cached):
    """Avoid global trims only with ample driver memory and bounded idle cache."""
    return free_driver >= requested + 512 * 1024**2 and cached <= 1024**3


class BulkState:
    def __init__(self):
        from modules.generation.outputs.bulk_saving import BulkSaver
        self.saver = BulkSaver()
        self.timing = OrderedDict()
        from backend.text_processing.cache_budget import live_cache_capacity
        self.conditions = ByteLRU(live_cache_capacity(), None)
        self.modulations = ByteLRU(32 * 1024**2, 128)
        self.graph = None

    def close(self):
        try:
            self.saver.close()
        finally:
            try:
                if self.graph is not None:
                    self.graph.clear()
                    self.graph = None
            finally:
                self.conditions.clear()
                self.modulations.clear()
                self.timing.clear()


@contextmanager
def bulk_scope(enabled):
    state = BulkState() if enabled else None
    token = _BULK.set(state)
    try:
        yield state
    finally:
        try:
            if state is not None:
                state.close()
        finally:
            _BULK.reset(token)


def current_bulk():
    return _BULK.get()


def evict_bulk_graph(model=None):
    """A retained (not executing) graph cannot survive owner mutation."""
    state = current_bulk()
    if state is None or state.graph is None:
        return
    slot = state.graph
    owner = getattr(model, "diffusion_model", model)
    if model is None or slot.key is not None and slot.key[0] == id(owner):
        state.graph = None
        slot.clear()


def flush_saves():
    state = current_bulk()
    if state is not None:
        state.saver.flush()
