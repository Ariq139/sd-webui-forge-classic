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


def test_mirror_capture_replay_and_cleanup():
    from backend.staged_weight_graph import allocate_mirror
    from backend.transfer_arena import arena_offsets
    from backend.resident_denoiser_graph import ReplaySlot
    device = torch.device("cuda",torch.cuda.current_device())
    if torch.cuda.mem_get_info(device)[0] < 1024**3:
        pytest.skip("insufficient graph headroom")
    block = torch.nn.Linear(128,64).eval().requires_grad_(False).half()
    names,sources = zip(*tuple(block.named_parameters()))
    offsets,size = arena_offsets(tuple(p.numel()*p.element_size() for p in sources))
    slot = ReplaySlot(128*1024**2)
    slot.partial_native_stage = True
    with torch.no_grad():
        slot.stage_mirror = allocate_mirror((names,sources,offsets,size),device)
        slot.external_bytes = size
        def invoke(values):
            return torch.func.functional_call(block,slot.stage_mirror[1],(values["x"],),tie_weights=False)
        try:
            for index in range(3):
                x = torch.full((8,128),index+1,device=device,dtype=torch.float16)
                expected = torch.nn.functional.linear(x,block.weight.cuda(),block.bias.cuda())
                actual = slot.run("mirror",device,{"x":x},invoke)
                if slot.disabled or actual is None:
                    pytest.skip("conservative capture admission declined")
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            assert slot.graph is not None
            assert block.weight.device.type == "cpu"
        finally:
            slot.clear()
        assert slot.stage_mirror is None and slot.external_bytes == 0


def test_graph_dispatch_preserves_stage_order_and_prefetch():
    from contextlib import nullcontext
    from backend.stage_runtime import StageDispatch
    blocks = [torch.nn.Identity() for _ in range(3)]
    device = torch.device("cuda",torch.cuda.current_device())
    calls = []
    class Prefetch:
        def __init__(self):
            self.device = device
        def stage_ahead(self, blocks, index, dtype):
            calls.append(("stage",index))
        def compute_scope(self):
            return nullcontext()
        def discard(self,block):
            calls.append(("discard",blocks.index(block)))
    runtime = StageDispatch(tuple((str(i),b) for i,b in enumerate(blocks)),prefetch=Prefetch())
    x = torch.ones((1,8,8),device=device)
    assert runtime.try_graph(blocks[0],x,lambda state:None) is None
    assert runtime.next_index == 0 and not calls
    runtime.run(blocks[0],x,x)
    result = runtime.try_graph(blocks[1],x,lambda state:x+1)
    assert result is not None and runtime.next_index == 2
    runtime.run(blocks[2],x,x)
    assert runtime.next_index == 3 and not runtime.disabled
    assert calls == [("stage",0),("discard",0),("discard",1),("stage",1),("stage",2),("discard",2)]
