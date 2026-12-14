import pytest
import torch

from backend.krea_weight_validation import sampled_weight_matches


@pytest.mark.parametrize("scale_shape", [(1,), (64,), (64, 1)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_sampled_validation_matches_native_scale_contract(scale_shape, with_bias):
    g = torch.Generator().manual_seed(2)
    x = torch.randn(17, 32, generator=g)
    q = torch.randint(-8, 8, (64, 32), dtype=torch.int8, generator=g)
    scale = torch.rand(scale_shape, generator=g)
    bias = torch.randn(64, generator=g) if with_bias else None
    expected = torch.nn.functional.linear(x, q.float()) * scale.reshape(-1)
    if bias is not None:
        expected = expected + bias
    assert sampled_weight_matches(expected, x, q, scale, bias)
    wrong = expected.clone()
    wrong[0, -1] += 10
    assert not sampled_weight_matches(wrong, x, q, scale, bias)
    wrong = expected.clone()
    wrong[0, 0] = float("nan")
    assert not sampled_weight_matches(wrong, x, q, scale, bias)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("scale_shape", [(1,), (64, 1)])
def test_dynamic_prompt_length_kernel(scale_shape):
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability() < (8, 0) or torch.version.hip:
        pytest.skip("Requires NVIDIA Ampere or newer")
    from backend.krea_weight_only_kernel import launch
    q = torch.arange(64 * 32, device="cuda", dtype=torch.int32).remainder(13).sub(6).to(torch.int8).reshape(64, 32)
    scale = torch.full(scale_shape, 0.125, device="cuda", dtype=torch.float32)
    bias = torch.ones(64, device="cuda", dtype=torch.float32)
    for m in (3, 17, 64, 17):
        x = torch.arange(m * 32, device="cuda", dtype=torch.float32).remainder(7).reshape(m, 32) / 16
        expected = torch.nn.functional.linear(x, q.float()) * scale.reshape(-1) + bias
        actual = launch(x, q, scale, bias)
        assert actual is not None
        torch.testing.assert_close(actual, expected, rtol=3e-3, atol=3e-4)
