from types import SimpleNamespace

import pytest
import torch

from backend.resident_shadows import GIB, ShadowPool, shadow_capacity, weight_stamp


class Weight:
    def __init__(self, raw, scale, device):
        self._qdata = raw
        self._params = SimpleNamespace(scale=scale, orig_dtype=torch.bfloat16,
            orig_shape=raw.shape, is_weight=True, convrot=True, convrot_groupsize=256, transposed=False)
        self._version = 0
        self._layout_cls = "TensorWiseINT8Layout"
        self.device = torch.device(device)


def test_adaptive_ram_capacity():
    assert shadow_capacity(16*GIB, 10*GIB) == 0
    assert shadow_capacity(32*GIB, 20*GIB) == 4*GIB
    assert shadow_capacity(64*GIB, 40*GIB) == 6*GIB
    assert shadow_capacity(32*GIB, 20*GIB, commit=2*GIB) == 0
    assert shadow_capacity(32*GIB, 20*GIB, pressure=1) == 0


@pytest.mark.parametrize("change", [None, "raw", "scale", "metadata", "source", "rebind"])
def test_pool_restores_only_exact_original(change):
    q = torch.ones(8, 8, dtype=torch.int8)
    scale = torch.ones(8)
    cpu = Weight(q, scale, "cpu")
    gpu = Weight(q.clone(), scale.clone(), "cuda:0")
    pool = ShadowPool()
    assert pool.put("block", cpu, gpu, 96, 128)
    assert pool.bytes == 96
    if change == "raw":
        gpu._qdata.add_(1)
    elif change == "scale":
        gpu._params.scale.add_(1)
    elif change == "metadata":
        gpu._params.convrot = False
    elif change == "source":
        cpu._qdata.add_(1)
    elif change == "rebind":
        gpu._qdata = gpu._qdata.clone()
    assert pool.take("block", gpu) is (cpu if change is None else None)
    assert pool.bytes == 0


def test_inference_and_budget_rejected():
    with torch.inference_mode():
        cpu = Weight(torch.ones(8, 8, dtype=torch.int8), torch.ones(8), "cpu")
    assert weight_stamp(cpu) is None
    gpu = Weight(torch.ones(8, 8, dtype=torch.int8), torch.ones(8), "cuda:0")
    pool = ShadowPool()
    assert not pool.put("a", cpu, gpu, 96, 128)
    cpu = Weight(torch.ones(8, 8, dtype=torch.int8), torch.ones(8), "cpu")
    assert not pool.put("a", cpu, gpu, 96, 95)
    assert pool.bytes == 0
