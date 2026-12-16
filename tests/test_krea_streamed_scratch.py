"""Transfer ownership and cache-contract checks; CUDA tests need no model."""
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch

from backend.krea_txt2img_cache import tensor_key
from backend.krea_streamed_int8 import acquire_streamed_scratch


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_direct_buffer_hash_preserves_payload_digest(dtype):
    x = torch.arange(30, dtype=dtype).reshape(5, 6).transpose(0, 1)
    old = sha256(x.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).digest()
    assert tensor_key(x) == (dtype, tuple(x.shape), old)


def test_oversize_scratch_is_not_retained(monkeypatch):
    import backend.krea_streamed_int8 as impl

    class FakeScratch:
        def __init__(self, device, compute, width, k, scale_count):
            self.key = (device, compute, width, k, scale_count)
            self.bytes = 2 * (width * k + scale_count * 4)

        def matches(self, *args):
            return self.key == args

    monkeypatch.setattr(impl, "StreamedScratch", FakeScratch)
    session = SimpleNamespace(streamed_scratch=None)
    device, compute = object(), object()
    a = acquire_streamed_scratch(session, device, compute, 128, 256, 128, 4 * 1024**2)
    assert a is session.streamed_scratch
    assert acquire_streamed_scratch(session, device, compute, 128, 256, 128, 4 * 1024**2) is a
    b = acquire_streamed_scratch(session, device, compute, 256, 256, 256, 4 * 1024**2)
    assert b is session.streamed_scratch and b is not a
    c = acquire_streamed_scratch(session, device, compute, 128, 256, 128, 32 * 1024)
    assert session.streamed_scratch is None and c is not b


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_reuse_copy_events_and_staging_addresses():
    device = torch.device("cuda", torch.cuda.current_device())
    session = SimpleNamespace(streamed_scratch=None)
    compute = torch.cuda.current_stream(device)
    a = acquire_streamed_scratch(session, device, compute, 128, 256, 128, 4 * 1024**2)
    result = []
    for i in range(3):
        scratch = acquire_streamed_scratch(session, device, compute, 128, 256, 128, 4 * 1024**2)
        assert scratch is a
        source = torch.full((128, 256), i + 1, dtype=torch.int8, pin_memory=True)
        scratch.copies.wait_stream(compute)
        with torch.cuda.stream(scratch.copies):
            scratch.buffers[0].copy_(source, non_blocking=True)
            scratch.ready[0].record(scratch.copies)
        compute.wait_event(scratch.ready[0])
        result.append(scratch.buffers[0].clone())
        scratch.done[0].record(compute)
        scratch.copies.synchronize()
    for i, value in enumerate(result):
        assert torch.all(value == i + 1)
