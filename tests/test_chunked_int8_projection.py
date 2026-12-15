"""CUDA-only native chunk geometry and output equivalence."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_native_int8_token_chunks_against_full_projection():
    from backend.quant_ops import ck, TensorWiseINT8Layout
    from backend.native_int8_rows import _cuda_backend, cutlass_eligible
    cuda = _cuda_backend()
    if cuda is None:
        pytest.skip("audited native ABI unavailable")
    device = torch.device("cuda")
    x = torch.randn((1, 1024, 1024), device=device, dtype=torch.float16)
    w = torch.randint(-127, 128, (1024,1024), device=device, dtype=torch.int8)
    scale = torch.full((1024,), 0.01, device=device, dtype=torch.float32)
    if not all(cutlass_eligible(x, m, 1024, 1024, cuda) for m in (256,1024)):
        pytest.skip("native backend geometry unavailable")
    with torch.no_grad():
        full = ck.int8_linear(x, w, scale, out_dtype=x.dtype)
        output = torch.empty_like(full)
        pointer = w.data_ptr()
        for start in range(0, 1024, 256):
            output[:, start:start+256].copy_(ck.int8_linear(x[:, start:start+256], w, scale, out_dtype=x.dtype))
            assert w.data_ptr() == pointer
        torch.testing.assert_close(output, full, rtol=0.02, atol=0.02)
