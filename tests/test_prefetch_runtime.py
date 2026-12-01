import pytest
import torch

from backend.prefetch_runtime import (
    TransferTiming, current_prefetch_session, release_idle_prefetch,
    reset_sampling_prefetch, sampling_prefetch_scope,
)


class Event:
    def __init__(self, elapsed=1, ready=True):
        self.elapsed = elapsed
        self.ready = ready

    def query(self):
        return self.ready

    def elapsed_time(self, end):
        assert end.ready
        return self.elapsed


def test_timing_waits_for_both_intervals_and_adapts():
    timing = TransferTiming()
    end = Event(ready=False)
    for _ in range(3):
        timing.submit((Event(1), end), (Event(4), Event()))
    assert timing.poll() and timing.samples == 0
    end.ready = True
    assert not timing.poll() and timing.samples == 3
    for _ in range(16):
        timing.submit((Event(10), Event()), (Event(2), Event()))
    assert timing.poll()


def test_invalid_samples_and_pending_limit():
    timing = TransferTiming()
    for _ in range(100):
        timing.submit((Event(float("nan")), Event()), (Event(0), Event()))
    assert len(timing.pending) == 16
    assert timing.poll() and timing.samples == 0 and not timing.pending


def test_pool_survives_matching_forward_and_is_bounded_and_released():
    owner = object()
    device = torch.device("cpu")
    with sampling_prefetch_scope() as session:
        timing, pool = session.acquire(owner, device, (1,), 64, True)
        assert pool.offer((torch.zeros(8),), 64)
        session.trim_idle()
        assert pool.bytes == 32
        assert session.acquire(owner, device, (1,), 64, True) == (timing, pool)
        assert pool.take((torch.zeros(8),), device) is not None
        pool.offer((torch.zeros(16),), 64)
        session.trim_idle()
        assert pool.bytes == 0
        pool.offer((torch.zeros(8),), 64)
        release_idle_prefetch()
        assert pool.bytes == 0
        pool.offer((torch.zeros(8),), 64)
        new_timing, new_pool = session.acquire(owner, device, (2,), 64, True)
        assert pool.bytes == 0 and new_pool is not pool and new_timing is not timing
        reset_sampling_prefetch()
        assert session.key is None
    assert current_prefetch_session() is None


def test_nested_sessions_and_exception_cleanup():
    with sampling_prefetch_scope() as outer:
        with pytest.raises(RuntimeError), sampling_prefetch_scope() as inner:
            _, pool = inner.acquire(object(), torch.device("cpu"), (), 64, True)
            pool.offer((torch.zeros(4),), 64)
            raise RuntimeError("interrupted")
        assert pool.bytes == 0 and current_prefetch_session() is outer
    assert current_prefetch_session() is None
