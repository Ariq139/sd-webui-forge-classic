import torch

from backend.streamed_prefix import StreamedPrefix, can_keep_prefix, prefix_bytes, source_stamp


def test_prefix_is_independently_owned_and_versioned():
    q = torch.arange(64, dtype=torch.int8).reshape(8, 8)
    scale = torch.ones(8)
    stamp = source_stamp(q, scale, "cuda:0", 4, 4)
    tile = StreamedPrefix(q, scale, stamp, q[:4].clone(), scale[:4].clone())
    assert tile.bytes == prefix_bytes(4, 8, 4)
    assert tile.matches(q, scale, stamp)
    assert not tile.matches(q, scale, source_stamp(q, scale, "cuda:0", 5, 4))
    assert not tile.matches(q, scale, source_stamp(q, scale, "cuda:0", 4, 2))
    q[0, 0] = 127
    assert tile.raw[0, 0] == 0
    assert not tile.matches(q, scale, source_stamp(q, scale, "cuda:0", 4, 4))
    scale.add_(1)
    assert torch.all(tile.scales == 1)


def test_prefix_rejects_unversioned_source():
    with torch.inference_mode():
        q = torch.zeros((4, 8), dtype=torch.int8)
    assert source_stamp(q, torch.ones(4), "cuda:0", 1, 4) is None


def test_prefix_charges_full_working_set_and_headroom():
    mib = 1024**2
    assert can_keep_prefix(8*mib, 128*mib, 32*mib, 64*mib, 700*mib, 100*mib)
    assert not can_keep_prefix(8*mib, 96*mib, 32*mib, 64*mib, 700*mib, 100*mib)
    assert not can_keep_prefix(8*mib, 128*mib, 32*mib, 64*mib, 600*mib, 100*mib)
    assert not can_keep_prefix(17*mib, 128*mib, 0, 64*mib, 700*mib, 100*mib)
