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


def test_revision_global_cap_and_pressure_reclaim():
    from backend.resident_shadows import pool_for, reclaim_shadows, has_shadows
    reclaim_shadows()
    root, other = torch.nn.Module(), torch.nn.Module()
    pool, cap = pool_for(root, 128, "r1")
    cpu = Weight(torch.ones(8, 8, dtype=torch.int8), torch.ones(8), "cpu")
    gpu = Weight(torch.ones(8, 8, dtype=torch.int8), torch.ones(8), "cuda:0")
    assert pool.put("a", cpu, gpu, 96, cap)
    second, limit = pool_for(other, 128, "r1")
    assert limit == 32 and second.bytes == 0
    assert has_shadows()
    assert pool_for(root, 128, "r2")[0].bytes == 0
    assert pool.put("a", cpu, gpu, 96, 128)
    reclaim_shadows()
    assert not has_shadows()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_int8_shadow_roundtrip():
    from importlib.metadata import version
    pytest.importorskip("comfy_kitchen")
    if version("comfy-kitchen") != "0.2.40":
        pytest.skip("Requires pinned native INT8 layout")
    from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout
    with torch.inference_mode(False), torch.no_grad():
        raw = torch.arange(64*256, dtype=torch.int32).remainder(127).to(torch.int8).reshape(64, 256)
        scale = torch.full((64, 1), 0.125, dtype=torch.float32)
        params = TensorWiseINT8Layout.Params(scale=scale, orig_dtype=torch.bfloat16,
            orig_shape=tuple(raw.shape), is_weight=True, convrot=True, convrot_groupsize=256, transposed=False)
        cpu = torch.nn.Parameter(QuantizedTensor(raw, "TensorWiseINT8Layout", params), requires_grad=False)
        gpu = torch.nn.Parameter(cpu.to("cuda", non_blocking=True), requires_grad=False)
        torch.cuda.current_stream().synchronize()
        assert torch.equal(cpu._qdata, gpu._qdata.cpu())
        assert torch.equal(cpu._params.scale, gpu._params.scale.cpu())
        pool = ShadowPool()
        assert pool.put("a", cpu, gpu, raw.numel() + scale.numel()*4, GIB)
        assert pool.take("a", gpu) is cpu
        assert pool.put("a", cpu, gpu, raw.numel() + scale.numel()*4, GIB)
        gpu._qdata.add_(1)
        assert pool.take("a", gpu) is None
