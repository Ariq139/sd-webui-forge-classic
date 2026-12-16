"""CUDA-only tests for additional row-tiled dequantization formats."""
import pytest
import torch
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("layout",["TensorCoreFP8E4M3Layout","TensorCoreFP8E5M2Layout","TensorCoreMXFP8Layout"])
def test_native_packed_row_subset(layout):
    from backend.quant_ops import QuantizedTensor
    from backend.quantized_storage import rowwise_storage_supported
    from backend.bounded_mixed_linear import dequantize_packed_rows
    with torch.no_grad():
        weight = torch.randn(256,256,device="cuda",dtype=torch.bfloat16)
        try:
            packed = QuantizedTensor.from_float(weight,layout)
        except (NotImplementedError,RuntimeError) as error:
            pytest.skip("layout kernel unavailable: "+str(error))
        if not rowwise_storage_supported(packed):
            pytest.skip("audited ABI or layout unavailable")
        full = packed.dequantize()
        with dequantize_packed_rows(packed,128,256,weight.device) as tile:
            torch.testing.assert_close(tile,full[128:256],rtol=0,atol=0)
