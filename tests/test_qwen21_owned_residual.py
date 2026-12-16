"""CUDA-only coverage of the owned Qwen Image 2.1 residual cleanup."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_owned_fp16_residual_matches_legacy_and_reuses_storage():
    from backend.nn.qwen21 import _finish_residual
    from backend.utils import fp16_fix

    with torch.no_grad():
        original = torch.tensor([float("nan"), float("inf"), -float("inf"), 0., -1., 65504.],
                                device="cuda", dtype=torch.float16)
        reference = fp16_fix(original)
        ordinary = _finish_residual(original)
        torch.testing.assert_close(ordinary, reference, rtol=0, atol=0)
        assert ordinary.data_ptr() != original.data_ptr()
        assert torch.isnan(original[0]).item()
        owned = original.clone()
        pointer = owned.data_ptr()
        result = _finish_residual(owned, owned=True)
        assert result is owned and result.data_ptr() == pointer
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
        # Never change other compute dtypes.
        bf16 = original.to(torch.bfloat16)
        assert _finish_residual(bf16, owned=True) is bf16
        assert torch.isnan(bf16[0]).item()


def test_owned_residual_guard_rejects_observable_or_non_native_paths(monkeypatch):
    from backend import single_gpu_fastpaths
    from backend.nn.qwen21 import QwenImage21Transformer2DModel, _native_owned_residuals

    monkeypatch.setattr(single_gpu_fastpaths, "single_gpu_flag", lambda name: name == "remaining_experiments")
    model = QwenImage21Transformer2DModel(in_channels=4, out_channels=4, num_layers=1,
        attention_head_dim=8, num_attention_heads=1, context_in_dim=8,
        axes_dims_rope=(2, 2, 4)).eval().requires_grad_(False)
    with torch.no_grad():
        hidden = torch.zeros((1, 8, 8), device="cuda", dtype=torch.float16)
        assert _native_owned_residuals(model, hidden, [], [], {}, {})
        assert not _native_owned_residuals(model, hidden, [hidden], [], {}, {})
        assert not _native_owned_residuals(model, hidden, [], [], {"patches": {}}, {})
        assert not _native_owned_residuals(model, hidden, [], [], {}, {"control": object()})
        hook = model.transformer_blocks[0].attn.register_forward_hook(lambda *args: None)
        try:
            assert not _native_owned_residuals(model, hidden, [], [], {}, {})
        finally:
            hook.remove()
        monkeypatch.setattr(single_gpu_fastpaths, "single_gpu_flag", lambda name: False)
        assert not _native_owned_residuals(model, hidden, [], [], {}, {})
