"""Shape/quality gates for native Comfy-Kitchen grouped attention."""
import pytest
import torch

from backend.ck_attention_policy import ck_int8_layout_supported, ck_causal_fallback_options
from backend.native_gqa import compatible_gqa, ck_gqa_eligible


class FakeCudaTensor:
    def __init__(self, shape, dtype=torch.float16, device="cuda:0", last_stride=1):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.ndim = len(self.shape)
        self.last_stride = last_stride

    def stride(self, index):
        return self.last_stride if index == -1 else 1


def test_compact_gqa_and_rectangular_attention_are_admitted():
    q = FakeCudaTensor((1, 16, 256, 128))
    k = FakeCudaTensor((1, 4, 512, 128))
    v = FakeCudaTensor((1, 4, 512, 128))
    assert ck_int8_layout_supported(q, k, v, 16, None, True, True)
    assert not ck_int8_layout_supported(q, k, v, 16, None, True, False)
    mask = FakeCudaTensor((1, 1, 256, 512), dtype=torch.bool)
    assert ck_int8_layout_supported(q, k, v, 16, mask, True, True)
    bad_mask = FakeCudaTensor((1, 1, 257, 512), dtype=torch.bool)
    assert not ck_int8_layout_supported(q, k, v, 16, bad_mask, True, True)


def test_non_gqa_reshaping_dtype_and_mask_contracts():
    q = FakeCudaTensor((1, 512, 1024), dtype=torch.bfloat16)
    k = FakeCudaTensor((1, 77, 1024), dtype=torch.bfloat16)
    v = FakeCudaTensor((1, 77, 1024), dtype=torch.bfloat16)
    assert ck_int8_layout_supported(q, k, v, 16, None, False)
    assert not ck_int8_layout_supported(q, k, v, 7, None, False)
    assert not ck_int8_layout_supported(
        q, k, FakeCudaTensor((1, 77, 1024)), 16, None, False)
    assert not ck_int8_layout_supported(
        q, k, v, 16, FakeCudaTensor((1, 1, 512, 77), torch.int8), False)


def test_invalid_native_layouts_decline_without_launching_kernel():
    bad_dim = FakeCudaTensor((1, 4, 128, 257))
    assert not ck_int8_layout_supported(bad_dim, bad_dim, bad_dim, 4, None, True)
    zeros = FakeCudaTensor((1, 2, 16, 0))
    assert not ck_int8_layout_supported(zeros, zeros, zeros, 2, None, True)
    assert not ck_int8_layout_supported(
        FakeCudaTensor((1, 16, 0)), FakeCudaTensor((1, 16, 0)),
        FakeCudaTensor((1, 16, 0)), 2, None, False)
    assert not ck_int8_layout_supported(
        FakeCudaTensor((1, 8, 128, 64), last_stride=2),
        FakeCudaTensor((1, 2, 128, 64)),
        FakeCudaTensor((1, 2, 128, 64)), 8, None, True, True)


def test_native_ck_gqa_never_implicitly_enables_int8_on_cpu():
    q = torch.randn(1, 8, 64, 64)
    k = torch.randn(1, 2, 64, 64)
    v = torch.randn(1, 2, 64, 64)
    assert compatible_gqa(q.half(), k.half(), v.half(), None, {})
    assert not ck_gqa_eligible(None, q.half(), k.half(), v.half(), None, {})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("q_len,k_len", [(128, 128), (64, 160)])
def test_native_ck_gqa_matches_repeated_ck(q_len, k_len):
    from backend.quant_ops import ck
    if not ck.int8_attention_is_available():
        pytest.skip("Comfy-Kitchen INT8 attention unavailable on device")
    device = torch.device("cuda:0")
    q = torch.randn(1, 8, q_len, 64, device=device, dtype=torch.float16)
    k = torch.randn(1, 2, k_len, 64, device=device, dtype=torch.float16)
    v = torch.randn(1, 2, k_len, 64, device=device, dtype=torch.float16)
    with torch.inference_mode():
        compact = ck.int8_attention(q, k, v)
        expanded = ck.int8_attention(
            q, k.repeat_interleave(4, dim=1),
            v.repeat_interleave(4, dim=1))
    assert compact.shape == expanded.shape
    torch.testing.assert_close(compact, expanded, atol=6e-2, rtol=6e-2)


def test_qwen_masked_causal_hint_does_not_request_square_sdpa():
    # Qwen-Image 2.1 supplies the per-segment causal mask explicitly.
    options = {"causal": True, "preferred_attention": "auto"}
    mask = torch.ones(1, 1, 16, 32, dtype=torch.bool)
    requested, adapted = ck_causal_fallback_options(options, mask)
    assert not requested
    assert adapted == {"preferred_attention": "auto"}
    assert options == {"causal": True, "preferred_attention": "auto"}


def test_unmasked_causal_request_keeps_explicit_native_sdpa():
    requested, adapted = ck_causal_fallback_options({"causal": True}, None)
    assert requested and adapted == {"_forge_causal": True}
    requested, adapted = ck_causal_fallback_options({"_forge_causal": True}, None)
    assert requested and adapted == {"_forge_causal": True}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("q_len,k_len", [(128, 128), (64, 160)])
def test_ck_masked_gqa_matches_expanded_ck(q_len, k_len):
    from backend.quant_ops import ck
    if not ck.int8_attention_is_available():
        pytest.skip("native CK attention unavailable on device")
    device = torch.device("cuda:0")
    torch.manual_seed(101)
    q = torch.randn(1, 8, q_len, 64, device=device, dtype=torch.float16)
    k = torch.randn(1, 2, k_len, 64, device=device, dtype=torch.float16)
    v = torch.randn_like(k)
    mask = torch.ones(1, 1, q_len, k_len, device=device, dtype=torch.bool)
    mask[..., ::8] = False
    with torch.inference_mode():
        result = ck.int8_attention(q, k, v, attn_mask=mask)
        expanded = ck.int8_attention(q, k.repeat_interleave(4, dim=1),
                                     v.repeat_interleave(4, dim=1), attn_mask=mask)
    torch.testing.assert_close(result, expanded, rtol=6e-2, atol=6e-2)
