import pytest
import torch

from backend.vae_output_transfer import OutputTransfer


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_async_output_transfer_owns_source_and_preserves_fp32(monkeypatch):
    from backend import memory_management as mm
    device = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setattr(mm, "PINNING_ENABLED", True)
    monkeypatch.setattr(mm, "PINNING_SUSPENDED", False)
    monkeypatch.setattr(mm, "MAX_PINNED_MEMORY", 1024**3)
    monkeypatch.setattr(mm, "TOTAL_PINNED_MEMORY", 0)
    monkeypatch.setattr(mm, "host_pressure_level", lambda: 0)
    monkeypatch.setattr(mm, "get_free_memory", lambda device: 1024**3)
    with torch.no_grad(), OutputTransfer(device, True, 0) as writer:
        original = torch.randn((1, 3, 64, 64), dtype=torch.float16, device=device)
        reference = original.float().cpu()
        if not writer.submit(0, original):
            pytest.skip("pinned host allocation not admitted")
        del original
        index, result = writer.take()
        assert index == 0 and result.device.type == "cpu"
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
        other = torch.ones_like(reference, device=device, dtype=torch.float16)
        assert writer.submit(1, other)
        assert writer.take()[0] == 1
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
    assert writer.pending is None and writer.bytes == 0
