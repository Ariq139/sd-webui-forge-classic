"""CUDA-only algebra and precision comparisons for complex additive adapters."""
import pytest
import torch
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("kind", ["loha", "lokr"])
def test_factorized_delta_matches_dense(kind):
    from backend.complex_adapter_bypass import factorized_delta
    def r(*shape):
        return torch.randn(shape,device="cuda",dtype=torch.float32)*0.1
    with torch.no_grad():
        if kind == "loha":
            a,b,c,d = r(13,2),r(2,12),r(13,3),r(3,12)
            weight = (a@b)*(c@d)
            plan = ("loha",(a,b,c,d,None,None),1.0,())
        else:
            a,b = r(3,4),r(5,3)
            weight = torch.kron(a,b)
            plan = ("lokr",(a,b,None,None,None,None,None),1.0,(tuple(a.shape),tuple(b.shape)))
        x = r(2,7,12)
        torch.testing.assert_close(factorized_delta(x,plan),torch.nn.functional.linear(x,weight),
                                   rtol=0.005,atol=0.0001)


@pytest.mark.parametrize("dtype",[torch.float16,torch.bfloat16])
@pytest.mark.parametrize("kind",["loha","lokr"])
def test_dense_bypass_tolerance_against_actual_adapter_merge(kind,dtype):
    from backend.complex_adapter_bypass import factorized_delta
    from backend.bounded_complex_adapter import plan_adapter
    from modules_forge.packages.comfy.weight_adapter.loha import LoHaAdapter
    from modules_forge.packages.comfy.weight_adapter.lokr import LoKrAdapter
    def r(*shape):
        return torch.randn(shape,device="cuda",dtype=torch.float32)*0.1
    if kind == "loha":
        adapter = LoHaAdapter(set(),(r(15,2),r(2,12),2.0,r(15,3),r(3,12),None,None,None))
    else:
        adapter = LoKrAdapter(set(),(r(3,4),r(5,3),None,None,None,None,None,None,None))
    with torch.no_grad():
        w = r(15,12).to(dtype)
        x = r(2,7,12).to(dtype)
        # Match OnlineLoRAPatch/LowVramPatch's actual computation dtype.
        merged = adapter.calculate_weight(w.clone(),"test",0.5,1.0,None,lambda x:x,dtype)
        ref = torch.nn.functional.linear(x,merged)
        plan = plan_adapter(adapter,tuple(w.shape),0.5)
        actual = torch.nn.functional.linear(x,w)
        actual.add_((factorized_delta(x.float(),plan)*plan[2]).to(dtype))
        torch.testing.assert_close(actual,ref,rtol=0.025,atol=0.004)


def test_prepared_group_reuses_and_invalidates_source(monkeypatch):
    from backend import physical_vram,prefetch_runtime,activation_quantization
    from backend.sampling.invariant_cache import (sampling_invariant_scope,invariant_revision,
        cached_complex_adapter_group,drop_complex_adapter_group)
    monkeypatch.setattr(physical_vram,"cuda_free_bytes",lambda device:4*1024**3)
    monkeypatch.setattr(prefetch_runtime,"request_workspace_cap",lambda:32*1024**2)
    monkeypatch.setattr(prefetch_runtime,"retained_transfer_bytes",lambda:0)
    monkeypatch.setattr(activation_quantization,"retained_activation_bytes",lambda:0)
    layer = torch.nn.Identity()
    source = torch.ones((8,8))
    x = torch.ones((2,8),device="cuda",dtype=torch.float16)
    plans = [("lora",(source,source),1.0,())]
    calls = []
    def prepare():
        calls.append(1)
        return ((source.to("cuda"),source.to("cuda")),)
    with torch.no_grad(),sampling_invariant_scope(1024**2) as cache,invariant_revision(1):
        first = cached_complex_adapter_group(layer,x,plans,512,prepare)
        assert first is not None
        assert cached_complex_adapter_group(layer,x,plans,512,prepare) is first
        assert len(calls)==1 and cache.adapter_bytes==512
        source.add_(1)
        second = cached_complex_adapter_group(layer,x,plans,512,prepare)
        assert second is not first and len(calls)==2 and cache.adapter_bytes==512
        drop_complex_adapter_group(layer)
        assert cache.adapter_bytes==0 and cache.bytes_used==0


def test_unadmitted_factor_group_does_not_rebuild(monkeypatch):
    from backend import physical_vram,prefetch_runtime,activation_quantization
    from backend.sampling.invariant_cache import (sampling_invariant_scope,invariant_revision,
        cached_complex_adapter_group)
    monkeypatch.setattr(physical_vram,"cuda_free_bytes",lambda device:4*1024**3)
    monkeypatch.setattr(prefetch_runtime,"request_workspace_cap",lambda:32*1024**2)
    monkeypatch.setattr(prefetch_runtime,"retained_transfer_bytes",lambda:0)
    monkeypatch.setattr(activation_quantization,"retained_activation_bytes",lambda:0)
    layer = torch.nn.Identity()
    source = torch.ones((8,8))
    x = torch.ones((2,8),device="cuda",dtype=torch.float16)
    plans = [("lora",(source,source),1.0,())]
    calls = []
    def too_large():
        calls.append(1)
        return ((torch.ones((16,16),device="cuda"),),)
    with torch.no_grad(),sampling_invariant_scope(1024**2) as cache,invariant_revision(1):
        for _ in range(2):
            assert cached_complex_adapter_group(layer,x,plans,512,too_large) is None
        assert len(calls)==1 and cache.adapter_bytes==0
