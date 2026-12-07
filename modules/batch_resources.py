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


class BulkState:
    def __init__(self):
        self.timing = OrderedDict()
        self.conditions = OrderedDict()
        self.condition_bytes = 0
        self.modulations = OrderedDict()
        self.modulation_bytes = 0
        self.graph = None

    def close(self):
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
