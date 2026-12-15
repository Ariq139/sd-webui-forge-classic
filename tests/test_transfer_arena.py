from backend.transfer_arena import arena_offsets


def test_arena_padding_is_charged():
    assert arena_offsets((257, 8, 32)) == ((0, 512, 768), 800)
    assert arena_offsets((1024, 32)) == ((0, 1024), 1056)


def test_cuda_arena_roundtrip():
    import pytest
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from unittest.mock import patch
    from backend.transfer_arena import allocate_parts, exact_arena, owned_storage_bytes
    from backend.staging_buffer_pool import StagingBufferPool
    sources = (torch.arange(257, dtype=torch.int16), torch.ones(3, dtype=torch.float32))
    with patch("backend.transfer_arena.arena_enabled", return_value=True):
        values = allocate_parts(sources, torch.device("cuda"))
        assert exact_arena(values)
        size = owned_storage_bytes(values)
        assert size == 780
        for dst, src in zip(values, sources):
            dst.copy_(src)
        torch.cuda.synchronize()
        pool = StagingBufferPool(size)
        assert not pool.offer(values, size)
        assert pool.offer(values, size, allow_arena=True)
        assert pool.bytes == size
        assert pool.take(sources, values[0].device, max_bytes=size-1) is None
        returned = pool.take(sources, values[0].device, max_bytes=size)
        assert pool.bytes == 0
        for dst, src in zip(returned, sources):
            torch.testing.assert_close(dst.cpu(), src)
