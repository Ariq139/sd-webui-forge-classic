"""Admission for ordinary final generation collages, not explicit script grids."""
from contextlib import contextmanager
from contextvars import ContextVar

DEFAULT_THRESHOLD = 32
_REQUEST_IMAGES = ContextVar("forge_grid_request_images", default=0)


@contextmanager
def grid_request_scope(count):
    token = _REQUEST_IMAGES.set(max(count, _REQUEST_IMAGES.get()))
    try:
        yield
    finally:
        _REQUEST_IMAGES.reset(token)


def normalize_threshold(value):
    # Zero is the explicit opt-out; malformed settings retain the safe default.
    if type(value) in (int, float) and value >= 0 and value % 1 == 0:
        return int(value)
    return DEFAULT_THRESHOLD


def requested_images(batch_size, batch_count, groups=None):
    """Count images, not regrouped sampling calls or directory subrequests."""
    count = batch_size * batch_count
    if groups is not None:
        count = max(count, sum(len(group) for group in groups))
    return max(count, _REQUEST_IMAGES.get())


def completed_images(images, omitted=0):
    """Returned masks and other auxiliary results are not generated samples."""
    return omitted + sum(not getattr(image, "_forge_auxiliary", False) for image in images)


def skip_automatic_grid(threshold, *, requested, completed, infinite=False, preserve=False):
    if preserve:
        return False
    threshold = normalize_threshold(threshold)
    return threshold > 0 and (infinite or max(requested, completed) >= threshold)
