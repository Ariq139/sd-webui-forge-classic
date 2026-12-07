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


def test_bake_block_tiles_matches_expansion_and_never_mutates_source():
    from backend.gguf_remap_tiles import bake_block_tiles
    raw = torch.arange(120, dtype=torch.uint8).reshape(10, 12)
    before = raw.clone()
    seen = []
    def bake(blocks):
        seen.append(blocks.shape[0])
        blocks.add_(1)
        return torch.cat((blocks, blocks[:, :2]), dim=1)
    actual = bake_block_tiles(raw, 12, bake, 3)
    expected = torch.cat((before + 1, before[:, :2] + 1), dim=1)
    assert seen == [3, 3, 3, 1]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(raw, before, rtol=0, atol=0)


def test_decode_checkpoint_rows_keeps_decoder_dtype_and_bounded_reads():
    from backend.gguf_remap_tiles import decode_checkpoint_rows
    dense = torch.randn(13, 8, dtype=torch.float32)
    calls = []
    def decode(a,b):
        calls.append((a,b))
        return dense[a:b]
    actual = decode_checkpoint_rows(*dense.shape, decode, budget=8*24*4)
    assert calls == [(0,4),(4,8),(8,12),(12,13)]
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, dense, rtol=0, atol=0)


@torch.no_grad()
def test_real_gguf_bake_tiles_preserve_exact_packed_representation():
    from types import SimpleNamespace
    from modules_forge.packages.gguf import quants
    from backend.gguf_remap_tiles import bake_block_tiles
    offsets = {quants.Q4_0: (0,), quants.Q4_1: (0,2), quants.Q8_0: (0,), quants.Q4_K: (0,2)}
    for quant, scale_offsets in offsets.items():
        for dtype in (torch.float16, torch.bfloat16):
            raw = torch.randint(0, 256, (19, quant.type_size), dtype=torch.uint8)
            for i, offset in enumerate(scale_offsets):
                raw[:, offset:offset+2] = torch.tensor([0.015625/(i+1)], dtype=torch.float16).view(torch.uint8)
            before = raw.clone()
            def bake(blocks):
                parent = SimpleNamespace(data=blocks, baked=False, computation_dtype=dtype)
                quant.bake(parent)
                return parent.data
            reference = bake(raw.clone())
            actual = bake_block_tiles(raw, quant.type_size, bake, 5)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            torch.testing.assert_close(raw, before, rtol=0, atol=0)
