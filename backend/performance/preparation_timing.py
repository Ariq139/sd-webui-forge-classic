"""Request-local preparation timings; no additional CUDA synchronization."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
import os
from time import perf_counter


_CURRENT = ContextVar("forge_preparation", default=None)


class Preparation:
    def __init__(self):
        self.start = perf_counter()
        self.times = {}
        self.first = set()
        self.closed = False

    def report(self, outcome):
        if self.closed:
            return
        self.closed = True
        details = ", ".join(f"{name}={seconds:.2f}s" + (f" ({count} calls)" if count > 1 else "")
                            for name, (seconds, count) in self.times.items()
                            if seconds >= 0.005)
        print(f"Preparation [{outcome}] {perf_counter() - self.start:.2f}s wall "
              f"(inclusive phases, GPU work may be asynchronous): {details}", flush=True)


@contextmanager
def preparation_scope():
    if _CURRENT.get() is not None or os.environ.get("FORGE_PREP_TIMINGS", "1") == "0":
        yield
        return
    state = Preparation()
    token = _CURRENT.set(state)
    try:
        yield
    except BaseException:
        state.report("failed before first evaluation")
        raise
    else:
        state.report("no denoiser evaluation")
    finally:
        _CURRENT.reset(token)


def preparation_request(fn):
    @wraps(fn)
    def run(*args, **kwargs):
        with preparation_scope():
            return fn(*args, **kwargs)
    return run


@contextmanager
def _measure(state, name):
    start = perf_counter()
    try:
        yield
    finally:
        if not state.closed:
            seconds, count = state.times.get(name, (0.0, 0))
            state.times[name] = (seconds + perf_counter() - start, count + 1)


def phase(name, *, first=False):
    state = _CURRENT.get()
    if state is None or state.closed:
        return nullcontext()
    if first:
        if name in state.first:
            return nullcontext()
        state.first.add(name)
    return _measure(state, name)


def timed(name):
    def decorate(fn):
        @wraps(fn)
        def run(*args, **kwargs):
            with phase(name):
                return fn(*args, **kwargs)
        return run
    return decorate


def finish_preparation():
    state = _CURRENT.get()
    if state is not None:
        state.report("first denoiser evaluation submitted")
