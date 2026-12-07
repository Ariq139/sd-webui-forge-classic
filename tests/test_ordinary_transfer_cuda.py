import pytest
import torch

from backend.ordinary_transfer import OrdinaryTransferPool


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_pooled_cuda_copy_and_consumer_lifetime():
    device = torch.device("cuda", torch.cuda.current_device())
    pool = OrdinaryTransferPool(4096)
    source = torch.arange(64, dtype=torch.float32).pin_memory()
    try:
        with pool.borrow((source,), device, 4096, 2**40) as values:
            assert values is not None
            pointer = values[0].data_ptr()
            first = values[0] * 2
        torch.cuda.synchronize(device)
        pool.reap(4096)
        source.add_(100)
        with pool.borrow((source,), device, 4096, 2**40) as values:
            assert values is not None and values[0].data_ptr() == pointer
            second = values[0] * 3
        torch.cuda.synchronize(device)
        torch.testing.assert_close(first.cpu(), torch.arange(64, dtype=torch.float32) * 2, rtol=0, atol=0)
        torch.testing.assert_close(second.cpu(), source * 3, rtol=0, atol=0)
    finally:
        pool.close()
