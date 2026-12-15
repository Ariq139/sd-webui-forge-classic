import pytest
import torch

from backend.conditioning_accumulator import ConditioningAccumulator


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_lazy_accumulators_match_eager_full_then_masked(dtype):
    x = torch.zeros((4, 4, 8, 8), dtype=dtype)
    acc = ConditioningAccumulator(x)
    value = torch.zeros_like(x)
    count = torch.full_like(x, 1e-37)
    assert acc.value is None
    full = torch.full_like(x, 2)
    weight = x.new_full((1, 1, 1, 1), 0.75)
    acc.add(full, weight, (8, 8, 0, 0), None)
    value += full * weight
    count += weight
    assert acc.count.numel() == 1
    mask = torch.full((2, 1, 4, 4), 0.5, dtype=dtype)
    patch = torch.ones((2, 4, 4, 4), dtype=dtype)
    acc.add(patch, mask, (4, 4, 1, 2), [0, 2])
    value[[0, 2], :, 1:5, 2:6] += patch * mask
    count[[0, 2], :, 1:5, 2:6] += mask
    assert acc.count.shape == x.shape
    torch.testing.assert_close(acc.finish(), value / count, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_inactive_condition_matches_legacy(dtype):
    x = torch.zeros((1, 4, 8, 8), dtype=dtype)
    torch.testing.assert_close(ConditioningAccumulator(x).finish(),
                               torch.zeros_like(x) / torch.full_like(x, 1e-37),
                               rtol=0, atol=0, equal_nan=True)
