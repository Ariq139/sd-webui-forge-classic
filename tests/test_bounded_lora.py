import pytest
import torch
from backend.bounded_lora import bounded_lora_add_, merge_tile_rows


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale", [1.0, 0.25, -0.5])
def test_chunked_merge_matches_reference(dtype, scale):
    generator = torch.Generator().manual_seed(12)
    weight = torch.randn(128, 96, generator=generator).to(dtype)
    up = torch.randn(128, 16, generator=generator).to(dtype)
    down = torch.randn(16, 96, generator=generator).to(dtype)
    delta = torch.mm(up, down)
    reference = weight + (delta if scale == 1.0 else scale * delta).to(dtype)
    result = bounded_lora_add_(weight.clone(), up, down, scale, 19)
    torch.testing.assert_close(result, reference, rtol=0.001, atol=0.001)


def test_budget_accounts_for_intermediates():
    rows = merge_tile_rows(8192, 8192, 4, 2)
    assert rows * 8192 * 10 <= 16 * 1024**2
    assert merge_tile_rows(4, 8, 2, 2) == 4
    assert merge_tile_rows(128, 8192, 4, 2, budget=1) == 1
