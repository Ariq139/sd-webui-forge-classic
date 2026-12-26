"""CPU regression contracts for the expanded native memory policy."""
from types import SimpleNamespace
from weakref import ref

import pytest
import torch

from backend.deferred_pins import demand_owner, pin_once
from backend.graph_span_policy import choose_span, graph_span_limit
from backend.host_tile_ring import HostTileRing, MIB, choose_ring_slots
from backend.staging_buffer_pool import StagingBufferPool
from backend.transfer_content_identity import TransferContent
from backend.packed_weight_identity import TransferSource


def tag(source):
    return (TransferContent(source, TransferSource(source, source), False), object())


def test_two_exact_sources_and_version_invalidation():
    pool = StagingBufferPool(16, content_slots=2)
    a, b = torch.ones(8, dtype=torch.int8), torch.zeros(8, dtype=torch.int8)
    av, bv = (a.clone(),), (b.clone(),)
    at, bt = tag(a), tag(b)
    assert pool.offer(av, 16, content=at)
    assert pool.offer(bv, 16, content=bt)
    assert pool.bytes == 16
    assert pool.take_cached((a,), a.device, a, max_bytes=7) is None
    a.add_(1)
    assert pool.take_cached((a,), a.device, a) is None
    assert pool.take_cached((b,), b.device, b) == (bv, bt[1])
    assert pool.take((a,), a.device) is av
    assert pool.bytes == 0 and not pool.contents


def test_pressure_and_ordinary_copy_prefer_untagged_storage():
    pool = StagingBufferPool(16, content_slots=2)
    source = torch.ones(8, dtype=torch.int8)
    cached, ordinary = (source.clone(),), (torch.empty_like(source),)
    stamp = tag(source)
    assert pool.offer(cached, 16, content=stamp)
    assert pool.offer(ordinary, 16)
    assert pool.take((source,), source.device) is ordinary
    assert pool.offer(ordinary, 16)
    pool.trim(8)
    assert pool.bytes == 8
    assert pool.take_cached((source,), source.device, source) == (cached, stamp[1])
    assert pool.bytes == 0


def test_two_sources_do_not_increase_budget():
    pool = StagingBufferPool(8, content_slots=2)
    a, b = torch.ones(8, dtype=torch.int8), torch.zeros(8, dtype=torch.int8)
    assert pool.offer((a.clone(),), 8, content=tag(a))
    assert pool.offer((b.clone(),), 8, content=tag(b))
    assert pool.bytes == 8 and len(pool.entries) == 1
    assert pool.take_cached((a,), a.device, a) is None
    pool.clear()
    assert not pool.entries and not pool.contents and pool.bytes == 0


def test_ring_admission_and_single_slot_wait():
    assert choose_ring_slots(12*MIB, 0, 0, 64*MIB, 512*MIB, 256*MIB, 0) == 2
    assert choose_ring_slots(20*MIB, 0, 0, 64*MIB, 512*MIB, 256*MIB, 0) == 1
    assert choose_ring_slots(20*MIB, 0, 16*MIB, 64*MIB, 512*MIB, 256*MIB, 0) == 0
    assert choose_ring_slots(12*MIB, 0, 0, 64*MIB, 512*MIB, 256*MIB, 1) == 0
    ring = HostTileRing(4, 8, 4, slots=1, allocate=lambda shape, dtype: torch.empty(shape, dtype=dtype))
    first, _ = ring.fill(0, torch.ones(4, 8, dtype=torch.int8), torch.ones(4))
    waits = []

    def wait():
        assert torch.all(first == 1)
        waits.append(True)

    ring.submitted(0, SimpleNamespace(synchronize=wait))
    second, scale = ring.fill(1, torch.full((2, 8), 3, dtype=torch.int8), torch.full((2,), 2.))
    assert waits == [True] and first.data_ptr() == second.data_ptr()
    assert torch.all(second == 3) and torch.all(scale == 2)
    assert ring.bytes == 4*8 + 4*4
    ring.drained()
    assert ring.events == [None]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_one_host_slot_alternating_gpu_destinations():
    ring = HostTileRing(32, 64, 32, slots=1)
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


def test_graph_span_preserves_margin_and_final_block():
    assert graph_span_limit(1023, 256, 256, 256) == 2
    assert graph_span_limit(1024, 256, 256, 256) == 3
    assert choose_span([True]*4, maximum=3) == (0, 3)
    assert choose_span([True]*3, maximum=3) == (0, 2)


class Patcher:
    pass


def test_demand_registration_requires_current_owner_revision_and_module():
    root = torch.nn.Module()
    root.diffusion_model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    root.current_weight_patches_uuid = "a"
    patcher = Patcher()
    patcher.model = root
    patcher.patches_uuid = "a"
    for name in ("patches", "backup", "weight_wrapper_patches", "object_patches", "object_patches_backup"):
        setattr(patcher, name, {})
    patcher.force_cast_weights = patcher.weight_inplace_update = False
    binding = (ref(patcher), "a", "diffusion_model.0.weight")
    module = root.diffusion_model[0]
    assert demand_owner(binding, root.diffusion_model, module) == (patcher, binding[2])
    assert demand_owner(binding, torch.nn.Module(), module) is None
    patcher.patches["weight"] = object()
    assert demand_owner(binding, root.diffusion_model, module) is None
    patcher.patches.clear()
    root.current_weight_patches_uuid = "b"
    assert demand_owner(binding, root.diffusion_model, module) is None
    root.current_weight_patches_uuid = "a"
    root.diffusion_model[0] = torch.nn.Linear(2, 2)
    assert demand_owner(binding, root.diffusion_model, module) is None
    del patcher
    assert demand_owner(binding, root.diffusion_model, module) is None


def test_failed_pin_is_not_repeated_within_request():
    attempts, calls = set(), []
    for _ in range(2):
        assert not pin_once(attempts, "a", lambda: calls.append(1), lambda: False)
    assert calls == [1]
