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
