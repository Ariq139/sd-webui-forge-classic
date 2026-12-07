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
