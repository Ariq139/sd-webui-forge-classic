import random

import pytest
import torch

from backend.pin_ranges import PinnedRanges, pin_ranges_overlap
from backend.projection_packing import coalesce_rows_many, joined_rows_many
from backend.sampling.sigma_transform import SigmaTransform, dpmpp_2m_coefficients


def test_pin_ranges_matches_linear_oracle():
    rng = random.Random(17)
    ranges, oracle = PinnedRanges(), {}
    for _ in range(3000):
        if oracle and rng.random() < 0.25:
            start = rng.choice(list(oracle))
            assert ranges.pop(start) == oracle.pop(start)
        else:
            start, size = rng.randrange(1, 10000), rng.randrange(1, 100)
            expected = any(start < other + length and other < start + size for other, length in oracle.items())
            assert pin_ranges_overlap(ranges, start, size) == expected
            assert pin_ranges_overlap(oracle, start, size) == expected
            if not expected:
                ranges[start] = oracle[start] = size
        assert dict(ranges) == oracle
    ranges.clear()
    assert not ranges


def test_pin_ranges_adjacent_duplicate_and_containment():
    ranges = PinnedRanges()
    ranges[100] = 10
    ranges[110] = 20
    assert not ranges.overlaps(90, 10)
    assert not ranges.overlaps(130, 5)
    for start, size in ((100, 10), (101, 1), (99, 32), (129, 2)):
        assert ranges.overlaps(start, size)
    with pytest.raises(ValueError):
        ranges[105] = 1
    del ranges[110]
    assert not ranges.overlaps(110, 20)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dpmpp_coefficients_match_scalar_and_refresh(dtype):
    sigmas = torch.tensor([12.0, 3.0, 1.0, 0.3, 0.0], dtype=dtype)
    transform = SigmaTransform(sigmas, dpmpp_2m_coefficients, True)
    for change in range(3):
        values = transform.fixed_values()
        assert transform.fixed_values() is values
        for i in range(len(sigmas) - 1):
            t, nxt = sigmas[i].log().neg(), sigmas[i + 1].log().neg()
            h = nxt - t
            torch.testing.assert_close(values[i, :2], torch.stack((nxt.neg().exp() / t.neg().exp(), (-h).expm1())), rtol=0, atol=0)
            if i and i + 1 < len(sigmas) - 1:
                r = (t - sigmas[i - 1].log().neg()) / h
                inv = 1 / (2 * r)
                torch.testing.assert_close(values[i, 2:], torch.stack((1 + inv, inv)), rtol=0, atol=0)
        if change == 0:
            sigmas[1] = 2.0
        else:
            sigmas.data = sigmas.clone() + 0.1
        assert transform.fixed_values() is not values
    assert SigmaTransform(sigmas, dpmpp_2m_coefficients, False).fixed_values() is None
    with torch.inference_mode():
        assert SigmaTransform(torch.ones(3), dpmpp_2m_coefficients, True).fixed_values() is None


@pytest.mark.parametrize("widths", [(16, 16, 16), (32, 16, 16, 32)])
def test_projection_group_coalescing_preserves_separate_values(widths):
    parts = tuple(torch.randint(-127, 128, (n, 16), dtype=torch.int8) for n in widths)
    views = coalesce_rows_many(*parts)
    assert views is not None
    full = joined_rows_many(*views)
    torch.testing.assert_close(full, torch.cat(parts))
    assert all(view.untyped_storage().data_ptr() == full.untyped_storage().data_ptr() for view in views)
    assert coalesce_rows_many(*views)[0] is views[0]
    assert joined_rows_many(*reversed(views)) is None
    assert coalesce_rows_many(parts[0], parts[0], parts[-1]) is None
    assert coalesce_rows_many(parts[0][:1], parts[-1]) is None
    for view, part in zip(views, parts):
        torch.testing.assert_close(view, part)
