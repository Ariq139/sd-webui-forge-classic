"""Request-scoped timing and idle staging storage; no global GPU allocations."""
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
import math

from backend.staging_buffer_pool import StagingBufferPool

_SESSION = ContextVar("forge_prefetch_session", default=None)
_MAX_PENDING = 16
_MAX_IDLE = 64 * 1024**2


class TransferTiming:
    """Compare completed copy-stream intervals to compute-stream intervals."""

    def __init__(self):
        self.pending = deque()
        self.copy_ms = self.compute_ms = 0.0
        self.samples = 0
        self.deep = True

    def submit(self, copy, compute):
        if len(self.pending) < _MAX_PENDING:
            self.pending.append((copy, compute))

    def poll(self):
        remaining = deque()
        for copy, compute in self.pending:
            if not (copy[1].query() and compute[1].query()):
                remaining.append((copy, compute))
                continue
            a, b = copy[0].elapsed_time(copy[1]), compute[0].elapsed_time(compute[1])
            if not (math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0):
                continue
            alpha = 1.0 if not self.samples else 0.25
            self.copy_ms += alpha * (a - self.copy_ms)
            self.compute_ms += alpha * (b - self.compute_ms)
            self.samples += 1
        self.pending = remaining
        if self.samples >= 3:
            # Hysteresis avoids alternating look-ahead when durations are close.
            if self.copy_ms < 0.60 * self.compute_ms:
                self.deep = False
            elif self.copy_ms > 0.85 * self.compute_ms:
                self.deep = True
        return self.deep


class PrefetchSession:
    def __init__(self):
        self.key = self.owner = None
        self.pool = None
        self.timing = None

    def acquire(self, owner, device, signature, budget, persistent):
        key = (id(owner), device, signature, budget, persistent)
        if self.key != key or self.owner is not owner:
            self.reset()
            self.key, self.owner = key, owner
            self.timing = TransferTiming()
            if persistent:
                self.pool = StagingBufferPool(budget)
        return self.timing, self.pool

    def trim_idle(self):
        if self.pool is not None:
            self.pool.trim(min(_MAX_IDLE, self.pool.budget // 2))

    def release_idle(self):
        if self.pool is not None:
            self.pool.clear()

    def reset(self):
        self.release_idle()
        self.key = self.owner = self.pool = self.timing = None


@contextmanager
def sampling_prefetch_scope():
    session = PrefetchSession()
    token = _SESSION.set(session)
    try:
        yield session
    finally:
        session.reset()
        _SESSION.reset(token)


def current_prefetch_session():
    return _SESSION.get()


def release_idle_prefetch():
    session = _SESSION.get()
    if session is not None:
        session.release_idle()


def reset_sampling_prefetch():
    session = _SESSION.get()
    if session is not None:
        session.reset()
