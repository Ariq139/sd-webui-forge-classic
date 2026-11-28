import pytest
import torch
from unittest import mock

from backend.fused_pointwise import cast_gated_residual
from backend.sampling.krea_cache import (
    _SamplingCache, cached_krea_text_features, sampling_krea_cache_scope,
    krea_text_fusion_condition,
)


def test_krea_standard_schedule_metadata_hits_without_invariant_scope():
    module = torch.nn.Identity().eval()
    context = torch.ones(1, 4, 8)
    compute = mock.Mock(side_effect=context.clone)
    with torch.no_grad(), sampling_krea_cache_scope(("model",)), krea_text_fusion_condition(("prompt",)):
        a = cached_krea_text_features(module, context, {"sampling_sigmas": torch.tensor([1.0, 0.0])}, compute)
        b = cached_krea_text_features(module, context.clone(), {"sampling_sigmas": torch.tensor([0.5, 0.0])}, compute)
        assert a is b and compute.call_count == 1
        cached_krea_text_features(module, context, {"patches": {}}, compute)
        assert compute.call_count == 2


def test_krea_cache_rejects_large_backing_storage():
    cache = _SamplingCache(("model",), max_bytes=16)
    cache.put("partial", torch.ones(100)[:2])
    assert not cache.entries and cache.bytes_used == 0
    cache.put("small", torch.ones(4))
    assert cache.bytes_used == 16


@pytest.mark.parametrize("cast_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_anima_residual_preserves_block_entry_cast_and_input(cast_dtype):
    residual = torch.randn(2, 3, 2, 2, 8, dtype=torch.float32)
    gate = torch.randn(2, 3, 1, 1, 8, dtype=torch.bfloat16)
    update = torch.randn_like(residual, dtype=torch.float16)
    before = residual.clone()
    expected = torch.addcmul(residual, gate.to(cast_dtype), update.to(cast_dtype))
    actual = cast_gated_residual(residual, gate, update, cast_dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(residual, before, rtol=0, atol=0)
    assert actual.data_ptr() != residual.data_ptr()
