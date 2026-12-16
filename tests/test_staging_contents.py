import torch

from backend.staging_buffer_pool import StagingBufferPool


class Version:
    def __init__(self, source):
        self.source, self.version = source, source._version

    def matches(self, source):
        return self.source is source and source._version == self.version


def test_content_hit_transfers_ownership_without_new_storage():
    pool = StagingBufferPool(128)
    source = torch.ones(8, dtype=torch.int8)
    values = (source.clone(),)
    event = object()
    assert pool.offer(values, 128, content=(Version(source), event))
    assert pool.bytes == 8
    assert pool.take_cached((source,), source.device, source) == (values, event)
    assert pool.bytes == 0 and not pool.contents


def test_mutation_and_ordinary_reuse_invalidate_contents():
    pool = StagingBufferPool(128)
    source = torch.ones(8, dtype=torch.int8)
    values = (source.clone(),)
    pool.offer(values, 128, content=(Version(source), object()))
    source.add_(1)
    assert pool.take_cached((source,), source.device, source) is None
    assert pool.bytes == 8 and not pool.contents
    assert pool.take((source,), source.device) is values
    pool.offer(values, 128, content=(Version(source), object()))
    assert pool.take((source,), source.device) is values
    assert not pool.contents
    pool.offer(values, 128)
    assert pool.take_cached((source,), source.device, source) is None


def test_replacement_and_pressure_never_retain_stale_tag():
    pool = StagingBufferPool(128)
    source = torch.ones(8, dtype=torch.int8)
    other = torch.zeros_like(source)
    pool.offer((source.clone(),), 128, content=(Version(source), object()))
    pool.offer((other.clone(),), 128, content=(Version(other), object()))
    assert pool.bytes == 8
    assert pool.take_cached((source,), source.device, source) is None
    pool.offer((other.clone(),), 128, content=(Version(other), object()))
    pool.trim(0)
    assert pool.bytes == 0 and not pool.contents
    pool.offer((source.clone(),), 128, content=(Version(source), object()))
    pool.clear()
    assert pool.bytes == 0 and not pool.contents
