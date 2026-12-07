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
