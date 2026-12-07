import torch

from backend.gguf_remap_tiles import permute_rows, permute_decoded_columns


def test_bounded_row_permutation_preserves_packed_bytes():
    rows = torch.randint(0, 256, (17, 144), dtype=torch.uint8)
    order = torch.randperm(rows.shape[0])
    before = rows.clone()
    actual = permute_rows(rows, order, budget=144*3)
    torch.testing.assert_close(actual, rows[order], rtol=0, atol=0)
    torch.testing.assert_close(rows, before, rtol=0, atol=0)


def test_bounded_decoded_column_permutation_uses_only_requested_rows():
    dense = torch.randn(23, 32, dtype=torch.float32)
    order = torch.randperm(dense.shape[1])
    calls = []
    def decode(a, b):
        calls.append((a,b))
        return dense[a:b]
    actual = permute_decoded_columns(*dense.shape, order, decode, budget=32*12*5)
    assert calls == [(0,5), (5,10), (10,15), (15,20), (20,23)]
    torch.testing.assert_close(actual, dense.half()[:,order], rtol=0, atol=0)
