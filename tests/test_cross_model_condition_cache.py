"""CUDA-only equivalence tests for native Wan/Qwen21 conditioning caches."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture(autouse=True)
def cache_workspace(monkeypatch):
    from backend import physical_vram, prefetch_runtime, activation_quantization
    monkeypatch.setattr(prefetch_runtime, "request_workspace_cap", lambda: 32 * 1024**2)
    monkeypatch.setattr(prefetch_runtime, "retained_transfer_bytes", lambda: 0)
    monkeypatch.setattr(activation_quantization, "retained_activation_bytes", lambda: 0)
    monkeypatch.setattr(physical_vram, "cuda_free_bytes", lambda device: 4 * 1024**3)


def test_qwen21_cached_geometry_matches_native():
    from backend.nn.qwen21 import QwenImage21Transformer2DModel
    from backend.sampling.invariant_cache import sampling_invariant_scope, invariant_revision, invariant_condition
    model = QwenImage21Transformer2DModel(in_channels=4, out_channels=4, num_layers=1,
        attention_head_dim=8, num_attention_heads=1, context_in_dim=8, axes_dims_rope=(2, 2, 4))
    model = model.cuda().half().eval().requires_grad_(False)
    with torch.no_grad():
        model.txt_in.text_norm.weight.zero_()
        latent = torch.randn((1, 4, 5, 6), device="cuda", dtype=torch.float16)
        context = torch.randn((1, 7, 8), device="cuda", dtype=torch.float16)
        expected = model.build_sequence(latent, context, [], [])
        with sampling_invariant_scope(1024**2) as cache, invariant_revision(1), invariant_condition("positive"):
            for _ in range(2):
                actual = model.build_sequence(latent, context, [], [], _cache_options={})
                torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
                torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
                torch.testing.assert_close(actual[2][0][2], expected[2][0][2], rtol=0, atol=0)
                assert actual[2][1] == expected[2][1]
            assert any(key[3] == "qwen21_text_projection" for key in cache.entries)
            assert any(key[3] == "qwen21_text_geometry" for key in cache.entries)


def test_wan_cross_kv_reuses_only_scoped_condition(monkeypatch):
    from backend.nn import wan
    from backend.cross_model_invariants import wan_context_scope
    from backend.sampling.invariant_cache import sampling_invariant_scope, invariant_revision, invariant_condition
    # Pure torch attention here isolates projection caching from kernel selection.
    def attend(q, k, v, heads):
        return torch.nn.functional.scaled_dot_product_attention(
            q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)).squeeze(1)
    monkeypatch.setattr(wan, "attention_function", attend)
    model = wan.WanT2VCrossAttention(16, 1).cuda().half().eval().requires_grad_(False)
    x = torch.randn((1, 9, 16), device="cuda", dtype=torch.float16)
    context = torch.randn((1, 7, 16), device="cuda", dtype=torch.float16)
    with torch.no_grad():
        reference = model(x, context)
        with sampling_invariant_scope(1024**2) as cache, invariant_revision(1), invariant_condition("positive"):
            with wan_context_scope(context, {}):
                first = model(x, context)
                cached = tuple(cache.entries.values())
                second = model(x, context)
                assert len(cached) == 1
                assert next(iter(cache.entries.values())) is cached[0]
                torch.testing.assert_close(first, reference, rtol=0, atol=0)
                torch.testing.assert_close(second, reference, rtol=0, atol=0)
            with invariant_condition("negative"), wan_context_scope(context, {}):
                model(x, context)
                assert len(cache.entries) == 2
