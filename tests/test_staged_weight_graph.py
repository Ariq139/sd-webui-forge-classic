"""CUDA-only fixed-address mirror and replay lifecycle tests."""
import pytest
import torch
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_mirror_has_stable_pointers_and_native_result():
    from backend.staged_weight_graph import allocate_mirror
    from backend.transfer_arena import arena_offsets
    block = torch.nn.Linear(128,64).eval().requires_grad_(False).half()
    params = tuple(block.named_parameters())
    names, sources = zip(*params)
    offsets,size = arena_offsets(tuple(p.numel()*p.element_size() for p in sources))
    with torch.no_grad():
        owner, mapping = allocate_mirror((names,sources,offsets,size),torch.device("cuda"))
        pointers = tuple(v.data_ptr() for v in mapping.values())
        x = torch.randn(8,128,device="cuda",dtype=torch.float16)
        result = torch.func.functional_call(block,mapping,(x,),tie_weights=False)
        expected = torch.nn.functional.linear(x,block.weight.cuda(),block.bias.cuda())
        torch.testing.assert_close(result,expected,rtol=0,atol=0)
        assert tuple(v.data_ptr() for v in mapping.values()) == pointers
        assert all(v.untyped_storage().data_ptr()==owner.data_ptr() for v in mapping.values())
        assert block.weight.device.type=="cpu"
