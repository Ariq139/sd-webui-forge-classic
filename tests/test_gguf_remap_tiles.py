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


@torch.no_grad()
def test_real_gguf_row_decoders_keep_full_table_values():
    from types import SimpleNamespace
    from modules_forge.packages.gguf import quants
    # Use the repository's actual GGUF baking and dequantization code,
    # independently of the heavyweight model-loader imports.
    offsets = {quants.Q4_0: (0,), quants.Q8_0: (0,), quants.Q4_K: (0, 2)}
    for quant, scale_offsets in offsets.items():
        n, k = 9, 512
        blocks = k // quant.block_size
        raw = torch.randint(0, 256, (n * blocks, quant.type_size), dtype=torch.uint8)
        for i, offset in enumerate(scale_offsets):
            raw[:, offset:offset+2] = torch.tensor([0.0078125/(i+1)], dtype=torch.float16).view(torch.uint8)
        rows = raw.reshape(n, -1)
        def decode(selection):
            parent = SimpleNamespace(data=selection.clone().reshape(-1, quant.type_size),
                                     baked=False, computation_dtype=torch.float16,
                                     shape=(selection.shape[0], k))
            quant.bake(parent)
            return quant.dequantize_pytorch(parent).to(torch.float16)
        expected = decode(rows)
        picked = torch.tensor([8, 0, 4, 4, 6], dtype=torch.long)
        torch.testing.assert_close(decode(rows.index_select(0, picked)), expected[picked], rtol=0, atol=0)
        order = torch.randperm(k)
        actual = permute_decoded_columns(n, k, order, lambda a,b: decode(rows[a:b]), budget=k*12*3)
        torch.testing.assert_close(actual, expected[:, order], rtol=0, atol=0)
