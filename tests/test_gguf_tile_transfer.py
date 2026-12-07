import pytest
import torch
from backend.gguf_tile_transfer import packed_tiles, tile_ranges


def test_blocking_tile_transfer_preserves_tail_and_source():
    source = torch.arange(35, dtype=torch.uint8).reshape(7, 5)
    assert list(tile_ranges(7, 3)) == [(0, 3), (3, 6), (6, 7)]
    original = source.clone()
    results = []
    with packed_tiles(source, torch.device("cpu"), 3) as tiles:
        for start, end, packed in tiles:
            torch.testing.assert_close(packed, original[start:end])
            results.append(packed.clone())
            packed.zero_()
    assert torch.equal(torch.cat(results), original)
    assert torch.equal(source, original)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_overlapped_tiles_copy_before_reuse_and_preserve_source():
    from unittest.mock import patch
    from backend import memory_management
    device = torch.device("cuda", torch.cuda.current_device())
    source = torch.randint(0, 256, (37, 129), dtype=torch.uint8, pin_memory=True)
    stream = torch.cuda.Stream(device=device)
    out = torch.empty_like(source, device=device)
    with patch.object(memory_management, "get_offload_stream", return_value=stream):
        with packed_tiles(source, device, 8, overlap=True) as tiles:
            for start, end, packed in tiles:
                out[start:end].copy_(packed)
                packed.zero_()
    assert torch.equal(out.cpu(), source)


def test_tile_budget_shrinks_to_available_capacity():
    from backend.gguf_tile_transfer import bounded_tile_rows
    assert bounded_tile_rows(64, 10, 100, 250, 1000, reserve=100) == 5
    assert bounded_tile_rows(64, 10, 100, 209, 1000, reserve=100) == 0
    assert bounded_tile_rows(64, 10, 100, 1000, 30, reserve=100) == 3


def test_packed_allocation_retry_disables_overlap_and_reaches_one_row():
    from backend.gguf_tile_transfer import retry_packed_tiles
    attempts, cleaned = [], []
    def run(rows, *, overlap):
        attempts.append((rows, overlap))
        if rows > 1:
            raise torch.OutOfMemoryError("allocation")
        return rows
    assert retry_packed_tiles(run, 9, lambda e: isinstance(e, torch.OutOfMemoryError),
                              lambda: cleaned.append(True), overlap=True) == 1
    assert attempts == [(9, True), (4, False), (2, False), (1, False)]
    assert len(cleaned) == 3


def test_packed_retry_never_swallows_device_errors_or_final_oom():
    from backend.gguf_tile_transfer import retry_packed_tiles
    cleaned = []
    def fail(rows, *, overlap):
        raise RuntimeError("illegal memory access")
    with pytest.raises(RuntimeError, match="illegal memory access"):
        retry_packed_tiles(fail, 8, lambda e: isinstance(e, torch.OutOfMemoryError),
                           lambda: cleaned.append(True))
    assert not cleaned
    def exhausted(rows, *, overlap):
        raise torch.OutOfMemoryError("allocation")
    with pytest.raises(torch.OutOfMemoryError):
        retry_packed_tiles(exhausted, 2, lambda e: isinstance(e, torch.OutOfMemoryError),
                           lambda: cleaned.append(True))
    assert len(cleaned) == 1
