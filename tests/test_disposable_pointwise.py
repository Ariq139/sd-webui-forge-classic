import pytest
import torch
import torch.nn.functional as F
from backend.fused_pointwise import disposable_silu_gate


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("fix", [False, True])
def test_disposable_gate_matches_eager_without_mutating_inputs(dtype, fix):
    x = torch.randn(5, 128).to(dtype)
    y = torch.randn_like(x)
    old_x, old_y = x.clone(), y.clone()
    expected = F.silu(x) * y
    if fix and dtype == torch.float16:
        expected = torch.nan_to_num(expected, nan=0., posinf=65504, neginf=-65504)
    result = disposable_silu_gate(x, y, fix_fp16=fix)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert torch.equal(x, old_x) and torch.equal(y, old_y)
