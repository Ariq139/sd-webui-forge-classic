import torch

from backend.staging_buffer_pool import StagingBufferPool


def test_pool_reuses_matching_storage_without_budget_overrun():
    pool = StagingBufferPool(80)
    a = (torch.empty(8, dtype=torch.float32),)
    b = (torch.empty(16, dtype=torch.float32),)
    assert pool.offer(a, 80)
    assert pool.bytes == 32
    assert pool.take((torch.empty_like(a[0]),), a[0].device) is a
    assert pool.bytes == 0
    assert pool.offer(a, 80)
    assert pool.offer(b, 80)
    assert pool.bytes == 64
    assert pool.take(a, a[0].device) is None
    assert pool.take(b, b[0].device) is b
    assert pool.bytes == 0


def test_pool_charges_idle_buffers_and_rejects_aliases():
    pool = StagingBufferPool(64)
    a = torch.empty(8, dtype=torch.float32)
    assert not pool.offer((a[:2],), 64)
    assert not pool.offer((a, a), 64)
    assert not pool.offer((a,), 31)
    assert pool.offer((a,), 64)
    assert pool.offer((torch.empty(8, dtype=torch.float32),), 64)
    assert pool.bytes == 32 and len(pool.entries) == 1
    assert pool.take((torch.empty(8, dtype=torch.float16),), a.device) is None
    pool.trim(31)
    assert pool.bytes == 0
    assert pool.offer((a,), 64)
    pool.clear()
    assert not pool.entries and pool.bytes == 0


def test_pool_reuses_equal_capacity_different_shape_but_not_partial_storage():
    pool = StagingBufferPool(64)
    original = torch.empty((2, 4), dtype=torch.float32)
    assert pool.offer((original,), 64)
    assert pool.take((torch.empty(7),), original.device) is None
    values = pool.take((torch.empty((4, 2)),), original.device)
    assert values is not None and values[0].shape == (4, 2)
    assert values[0].data_ptr() == original.data_ptr()
    assert pool.bytes == 0
    assert pool.offer(values, 64)
    assert not pool.offer((values[0][:1],), 64)
