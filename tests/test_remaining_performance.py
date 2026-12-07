import pytest
import torch
import torch.nn.functional as F

from backend.remaining_performance import (eager_int8_epilogue, feather_mask,
    gather_packed_rows, lora_addmm, packed_row_view, preview_uint8, upsample_conv_weight)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_feather_original_order(dtype):
    shape, feathers = (5, 7), (4, 3)
    original = torch.ones((2, 3, *shape), dtype=dtype)
    for dim, feather in enumerate(feathers, 2):
        for t in range(feather):
            a = (t + 1) / feather
            original.narrow(dim, t, 1).mul_(a)
            original.narrow(dim, original.shape[dim] - 1 - t, 1).mul_(a)
    actual = feather_mask(shape, feathers, dtype=dtype, device="cpu")
    torch.testing.assert_close(actual.expand_as(original), original, atol=0, rtol=0)


def test_lora_addmm_shape_and_reference():
    torch.manual_seed(2)
    output = torch.randn(2, 5, 11)
    hidden = torch.randn(2, 5, 4)
    up = torch.randn(11, 4)
    expected = output + F.linear(hidden, up) * 0.7
    torch.testing.assert_close(lora_addmm(output, hidden, up, 0.7), expected)


def test_packed_rows_preserve_duplicates_and_order():
    rows = packed_row_view(torch.arange(48, dtype=torch.uint8).reshape(4, 12), 4, 32, 8, 3)
    ids = torch.tensor([[3, 1, 3, 0]])
    selected, inverse = gather_packed_rows(rows, ids)
    torch.testing.assert_close(selected[inverse], rows[ids])
    assert gather_packed_rows(rows, torch.tensor([-1])) is None
    assert packed_row_view(rows, 4, 33, 8, 3) is None


@pytest.mark.parametrize("shape", [(1, 3, 3, 5), (2, 3, 1, 1), (1, 3, 1, 8)])
def test_implicit_nearest_conv_boundaries(shape):
    torch.manual_seed(3)
    x = torch.randn(*shape)
    weight = torch.randn(4, 3, 3, 3)
    bias = torch.randn(4)
    expected = F.conv2d(F.interpolate(x, scale_factor=2, mode="nearest"), weight, bias, padding=1)
    actual = F.conv_transpose2d(x, upsample_conv_weight(weight), bias, stride=2, padding=1)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_preview_conversion_matches_old_order(dtype):
    image = torch.linspace(-0.2, 1.2, 300, dtype=dtype)
    expected = image.clone().mul_(255.0).round_().clamp_(0.0, 255.0).to(torch.uint8)
    torch.testing.assert_close(preview_uint8(image), expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_int8_epilogue_cast_then_bias(dtype):
    acc = torch.arange(-20, 20, dtype=torch.int32).reshape(5, 8)
    row = torch.linspace(.01, .1, 5).reshape(-1, 1)
    scale = torch.linspace(.1, .5, 8).reshape(1, -1)
    bias = torch.linspace(-1, 1, 8)
    expected = (acc.float() * (row * scale)).to(dtype) + bias.to(dtype)
    torch.testing.assert_close(eager_int8_epilogue(acc, row, scale, bias, dtype), expected, atol=0, rtol=0)


from backend.remaining_performance import (bounded_int8_row_chunks, complete_prefix_sources,
    consecutive_tile_groups)


def test_prefix_sources_only_complete_unpadded_prefix():
    rows = {"a": [1, 2], "b": [1, 2, 3], "c": [1, 2, 3, 4],
            "divergent": [1, 2, 7], "pad": [1, 2, 99], "missing": None}
    assert complete_prefix_sources(rows, special_tokens=(99,)) == {"a": "c", "b": "c"}


def test_consecutive_tile_groups_order_and_shape():
    tiles = [(torch.zeros((1, 2, width)), index)
             for index, width in enumerate([4, 4, 3, 4, 4, 4])]
    groups = list(consecutive_tile_groups(tiles, lambda t: t.shape[-1] == 4))
    assert [[i for _, i in group] for group in groups] == [[0, 1], [2], [3, 4], [5]]
    assert all(len(group) == 1 for group in consecutive_tile_groups(tiles, lambda _: False))


@pytest.mark.parametrize("m,n,budget", [(512, 16384, 8 * 1024**2),
                                        (1040, 4096, 2 * 1024**2),
                                        (264, 4096, 1024**2)])
def test_int8_chunk_alignment_and_limit(m, n, budget):
    chunks = bounded_int8_row_chunks(m, n, budget)
    assert chunks and chunks[0][0] == 0 and chunks[-1][1] == m
    assert all((end - start) >= 32 and (end - start) % 8 == 0
               and (end - start) * n * 4 <= budget for start, end in chunks)
    assert all(a[1] == b[0] for a, b in zip(chunks, chunks[1:]))
    assert bounded_int8_row_chunks(65, n, budget) is None
