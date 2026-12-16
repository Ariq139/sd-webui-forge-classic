"""Requires a CUDA device; no CPU-only PyTorch test is run."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_prefix_cache_restores_prefix_and_computes_only_new_target(monkeypatch):
    from backend import attention, physical_vram, prefetch_runtime, activation_quantization
    from backend.qwen21_prefix_cache import run_prefix_block
    from backend.sampling.invariant_cache import sampling_invariant_scope, invariant_revision, invariant_condition
    device = torch.device("cuda")
    monkeypatch.setattr(physical_vram, "cuda_free_bytes", lambda device: 4 * 1024**3)
    monkeypatch.setattr(prefetch_runtime, "request_workspace_cap", lambda: 32 * 1024**2)
    monkeypatch.setattr(prefetch_runtime, "retained_transfer_bytes", lambda: 0)
    monkeypatch.setattr(activation_quantization, "retained_activation_bytes", lambda: 0)
    block = torch.nn.Identity().eval().cuda()
    context = torch.randn((1, 64, 8), device=device, dtype=torch.float16)
    pe = torch.empty((1, 128, 1), device=device, dtype=torch.float16)
    widths = []

    def attend(q, k, v, heads, **kwargs):
        return v.flatten(2).mean(dim=1, keepdim=True).expand(-1, q.shape[1], -1)

    monkeypatch.setattr(attention, "attention_function", attend)
    monkeypatch.setattr(attention, "attention_pytorch", attend)

    def full(q, k, v, heads, preferred_attention=None):
        prefix = attend(q[:, :64], k[:, :64], v[:, :64], heads)
        target = attend(q[:, 64:], k, v, heads)
        return torch.cat((prefix, target), dim=1)

    def compute(x, pe, attn, prefix, owned):
        widths.append(x.shape[1])
        v = x.unsqueeze(2)
        return x + attn(v, v, v, 1)

    def input_for(target):
        return torch.cat((context, target), dim=1)

    with torch.no_grad(), sampling_invariant_scope(1024**2) as cache, invariant_revision(1), invariant_condition("positive"):
        first = input_for(torch.zeros_like(context))
        second = input_for(torch.ones_like(context))
        expected = compute(second.clone(), pe, full, 64, True)
        widths.clear()
        run_prefix_block(block, first, pe, full, 64, {}, (context, {}, ("geometry",)), compute, attend)
        assert len(cache.entries) == 1
        actual = run_prefix_block(block, second.clone(), pe, full, 64, {}, (context, {}, ("geometry",)), compute, attend)
        assert widths == [128, 64]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with invariant_condition("negative"):
            run_prefix_block(block, second.clone(), pe, full, 64, {}, (context, {}, ("geometry",)), compute, attend)
        assert widths[-1] == 128
