from types import SimpleNamespace

import torch

from backend.block_scale_layout import block_scale_fields


def test_nvfp4_padded_shape_and_scale_contract():
    q = torch.empty((144, 40), dtype=torch.uint8)
    p = SimpleNamespace(orig_shape=(129, 65), scale=torch.ones(1), block_scale=torch.empty((256, 8), dtype=torch.float8_e4m3fn), transposed=False)
    assert block_scale_fields("TensorCoreNVFP4Layout", q, p) == (("scale", "block_scale"), (("transposed", False),))
    p.block_scale = p.block_scale.reshape(-1)
    assert block_scale_fields("TensorCoreNVFP4Layout", q, p) is not None
    p.block_scale = torch.empty((144, 5), dtype=torch.float8_e4m3fn)
    assert block_scale_fields("TensorCoreNVFP4Layout", q, p) is None


def test_mxfp8_padded_shape_and_scale_contract():
    q = torch.empty((160, 96), dtype=torch.float8_e4m3fn)
    p = SimpleNamespace(orig_shape=(129, 65), scale=torch.empty((256, 4), dtype=torch.float8_e8m0fnu), transposed=False)
    assert block_scale_fields("TensorCoreMXFP8Layout", q, p) == (("scale",), (("transposed", False),))
    p.transposed = True
    assert block_scale_fields("TensorCoreMXFP8Layout", q, p) is None
    p.transposed = False
    assert block_scale_fields("TensorCoreMXFP8Layout", q[:, :64], p) is None
