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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pending_output_declines_overlap_when_next_decode_reserve_is_lost(monkeypatch):
    from backend import memory_management as mm, physical_vram
    device = torch.device("cuda", torch.cuda.current_device())
    with OutputTransfer(device, True, 128 * 1024**2) as writer:
        monkeypatch.setattr(mm, "PINNING_ENABLED", True)
        monkeypatch.setattr(mm, "PINNING_SUSPENDED", False)
        monkeypatch.setattr(mm, "MAX_PINNED_MEMORY", 1024**3)
        monkeypatch.setattr(mm, "TOTAL_PINNED_MEMORY", 0)
        monkeypatch.setattr(mm, "host_pressure_level", lambda: 0)
        monkeypatch.setattr(mm, "get_free_memory", lambda device: 1024**3)
        monkeypatch.setattr(physical_vram, "cuda_free_bytes", lambda device: 1024**3)
        raw = torch.ones((1, 3, 32, 32), device=device, dtype=torch.float16)
        if not writer.submit(0, raw):
            pytest.skip("pinned host allocation not admitted")
        assert writer.can_overlap()
        monkeypatch.setattr(mm, "get_free_memory", lambda device: 128 * 1024**2)
        assert not writer.can_overlap()
        index, result = writer.take()
        assert index == 0 and writer.pending is None
        torch.testing.assert_close(result, raw.float().cpu(), rtol=0, atol=0)
