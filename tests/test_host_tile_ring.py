import pytest
import torch

from backend.host_tile_ring import HostTileRing, MIB, ring_admitted


def test_ring_bounds_host_registrations_and_pressure():
    assert ring_admitted(16*MIB, 32*MIB, 0, 64*MIB, 512*MIB, 256*MIB, 0)
    assert not ring_admitted(33*MIB, 0, 0, 64*MIB, 512*MIB, 256*MIB, 0)
    assert not ring_admitted(16*MIB, 40*MIB, 16*MIB, 64*MIB, 512*MIB, 256*MIB, 0)
    assert not ring_admitted(16*MIB, 0, 24*MIB, 64*MIB, 512*MIB, 256*MIB, 0)
    assert not ring_admitted(16*MIB, 0, 0, 64*MIB, 260*MIB, 256*MIB, 0)
    assert not ring_admitted(16*MIB, 0, 0, 64*MIB, 512*MIB, 256*MIB, 1)


def test_slot_waits_before_overwrite_and_preserves_other_slot():
    ring = HostTileRing(4, 8, 4, allocate=lambda shape, dtype: torch.empty(shape, dtype=dtype))
    first, s = ring.fill(0, torch.ones(4, 8, dtype=torch.int8), torch.ones(4))
    pointer = first.data_ptr()
    ring.fill(1, torch.full((4, 8), 3, dtype=torch.int8), torch.full((4,), 5.))
    waits = []
    class Event:
        def synchronize(self):
            assert torch.all(first == 1)
            waits.append(True)
    ring.submitted(0, Event())
    new, scale = ring.fill(0, torch.full((2, 8), 7, dtype=torch.int8), torch.full((2, 1), 9.))
    assert waits == [True]
    assert pointer == new.data_ptr()
    assert torch.all(new == 7) and torch.all(scale == 9)
    assert torch.all(ring.raw[1] == 3) and torch.all(ring.scales[1] == 5)
    assert ring.bytes == 2 * (4*8 + 4*4)
    ring.drained()
    assert ring.events == [None, None]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_pinned_ring_async_copy():
    ring = HostTileRing(32, 64, 32)
    stream = torch.cuda.Stream()
    outputs = []
    try:
        for i in range(4):
            slot = i % 2
            raw, scale = ring.fill(slot, torch.full((32, 64), i, dtype=torch.int8), torch.full((32,), float(i)))
            with torch.cuda.stream(stream):
                outputs.append((raw.to("cuda", non_blocking=True), scale.to("cuda", non_blocking=True)))
                event = torch.cuda.Event()
                event.record(stream)
            ring.submitted(slot, event)
    finally:
        stream.synchronize()
        ring.drained()
    for i, (raw, scale) in enumerate(outputs):
        assert torch.all(raw == i) and torch.all(scale == i)
