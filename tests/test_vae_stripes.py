import pytest
import torch

from backend.vae_stripes import StripeAccumulator


@pytest.mark.parametrize("add", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_stripe_blending_matches_full_accumulators(add, fused):
    dest = torch.randn(1, 3, 11, 13)
    original = dest.clone()
    full = torch.zeros_like(dest)
    divisor = torch.zeros(1, 1, 11, 13)
    stripe = StripeAccumulator(dest, add=add)
    for y in (0, 4, 8):
        for x in (0, 5, 10):
            h, w = min(6, 11 - y), min(7, 13 - x)
            pixels = torch.randn(1, 3, h, w)
            mask = torch.rand(1, 1, h, w) + 0.1
            full[..., y:y+h, x:x+w].add_(pixels * mask)
            divisor[..., y:y+h, x:x+w].add_(mask)
            stripe.blend(pixels, mask, y, x, fused=fused)
            assert stripe.total.shape[-2] <= 6
    stripe.finish()
    expected = full / divisor
    if add:
        expected = original + expected
    torch.testing.assert_close(dest, expected, rtol=1e-5 if fused else 0, atol=1e-6 if fused else 0)


@pytest.mark.parametrize("add", [False, True])
def test_circular_stripe_reuses_storage_across_wrap_and_gaps(add):
    dest = torch.randn(1, 2, 21, 9)
    base = dest.clone()
    stripe = StripeAccumulator(dest, add=add)
    full = torch.zeros_like(dest)
    div = torch.zeros(1, 1, 21, 9)
    pointers = set()
    for y in (0, 3, 6, 9, 16):
        for x in (0, 4):
            h, w = min(5, 21-y), min(5, 9-x)
            p = torch.randn(1, 2, h, w)
            m = torch.rand(1, 1, h, w) + .1
            stripe.blend(p, m, y, x)
            pointers.add(stripe.total.data_ptr())
            full[..., y:y+h, x:x+w].add_(p*m)
            div[..., y:y+h, x:x+w].add_(m)
    stripe.finish()
    expected = full / div
    if add:
        expected = base + expected
    assert len(pointers) == 1
    torch.testing.assert_close(dest, expected, rtol=0, atol=0, equal_nan=True)


def test_circular_stripe_preserves_overlap_on_capacity_growth():
    dest = torch.empty(1, 1, 9, 3)
    stripe = StripeAccumulator(dest)
    full = torch.zeros_like(dest)
    div = torch.zeros_like(dest)
    for y, h in ((0, 3), (2, 5), (5, 4)):
        p = torch.randn(1, 1, h, 3)
        m = torch.ones_like(p)
        stripe.blend(p, m, y, 0)
        full[..., y:y+h, :].add_(p)
        div[..., y:y+h, :].add_(m)
    stripe.finish()
    torch.testing.assert_close(dest, full/div, rtol=0, atol=0)
