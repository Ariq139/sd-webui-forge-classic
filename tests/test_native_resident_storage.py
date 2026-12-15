from dataclasses import dataclass
import torch
import pytest

from backend.native_resident_storage import dense_storage, packed_stamp
from backend.resident_shadows import tensor_stamp, weight_stamp


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_dense_storage_and_stamp(dtype):
    w = torch.nn.Parameter(torch.ones(8, 16, dtype=dtype), requires_grad=False)
    assert dense_storage(w).parts == (w,)
    before = weight_stamp(w)
    assert before is not None
    w.add_(1)
    assert weight_stamp(w) != before
    assert weight_stamp(w)[1:] == before[1:]


def test_dense_views_grad_and_inference_decline():
    assert dense_storage(torch.nn.Parameter(torch.ones(8, 8))) is None
    assert dense_storage(torch.nn.Parameter(torch.ones(8, 8)[:4], requires_grad=False)) is None
    with torch.inference_mode():
        w = torch.nn.Parameter(torch.ones(8, 8), requires_grad=False)
        assert dense_storage(w) is None


def test_packed_stamp_checks_every_scale_and_metadata():
    @dataclass
    class Params:
        scale: torch.Tensor
        zeros: torch.Tensor
        group_size: int
        orig_shape: tuple
    class Weight:
        _layout_cls = "TensorCoreAWQW4A16Layout"
        _version = 0
    w = Weight()
    w._qdata = torch.zeros(8, 8, dtype=torch.int8)
    w._params = Params(torch.ones(2), torch.zeros(2), 4, (8, 16))
    before = packed_stamp(w, tensor_stamp)
    assert before is not None
    w._params.zeros.add_(1)
    assert packed_stamp(w, tensor_stamp) != before
    w._params.group_size = 8
    assert packed_stamp(w, tensor_stamp)[1:] != before[1:]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dense_shadow_actual_device_roundtrip():
    from backend.resident_shadows import ShadowPool
    w = torch.nn.Parameter(torch.ones(8, 16), requires_grad=False)
    gpu = torch.nn.Parameter(w.to("cuda"), requires_grad=False)
    pool = ShadowPool()
    assert pool.put("linear", w, gpu, w.numel()*w.element_size(), 4096)
    assert pool.take("linear", gpu) is w
    assert pool.put("linear", w, gpu, w.numel()*w.element_size(), 4096)
    gpu.add_(1)
    assert pool.take("linear", gpu) is None
