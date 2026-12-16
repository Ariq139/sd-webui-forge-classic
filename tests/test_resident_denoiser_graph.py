import pytest
import torch
from backend.resident_denoiser_graph import ReplaySlot, input_signature, static_inputs, tensor_stamp, update_static


def test_static_signatures_update_values_and_preserve_ownership():
    values = {'x': torch.ones(2, 3), 'option:cond_indices': [0], 'y': None}
    original = input_signature(values)
    static = static_inputs(values)
    values['x'].add_(2)
    assert input_signature(values) == original
    update_static(static, values)
    torch.testing.assert_close(static['x'], values['x'])
    assert static['x'].data_ptr() != values['x'].data_ptr()
    values['option:cond_indices'].append(1)
    assert static['option:cond_indices'] == [0] and input_signature(values) != original
    assert input_signature({'x': torch.ones(2, 3).T}) is None
    assert input_signature({'callback': object()}) is None


def test_weight_stamp_invalidates_mutation_and_rebinding():
    weight = torch.nn.Parameter(torch.ones(2, 3), requires_grad=False)
    a = tensor_stamp(weight, storage=True)
    weight.add_(1)
    assert tensor_stamp(weight, storage=True) != a
    a = tensor_stamp(weight, storage=True)
    weight.data = torch.zeros_like(weight)
    assert tensor_stamp(weight, storage=True) != a
    with torch.inference_mode():
        assert tensor_stamp(torch.ones(2), storage=True) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_cuda_slot_replays_changed_inputs_and_owns_output():
    device = torch.device('cuda', torch.cuda.current_device())
    slot = ReplaySlot(512 * 1024**2)
    if torch.cuda.mem_get_info(device)[0] < 1024**3:
        pytest.skip('insufficient graph headroom')
    x = torch.ones(2, 16, device=device)
    def invoke(values):
        return values['x'] * 2 + 1
    try:
        with torch.no_grad():
            first = slot.run('shape', device, {'x': x}, invoke)
            if slot.disabled:
                pytest.skip('conservative peak budget')
            x.fill_(2)
            second = slot.run('shape', device, {'x': x}, invoke)
            assert slot.graph is not None
            x.fill_(3)
            third = slot.run('shape', device, {'x': x}, invoke)
            torch.testing.assert_close(first, torch.full_like(x, 3))
            torch.testing.assert_close(second, torch.full_like(x, 5))
            torch.testing.assert_close(third, torch.full_like(x, 7))
    finally:
        slot.clear()


def test_dead_owner_and_shape_change_disable_slot_without_cuda():
    import weakref
    weight = torch.ones(1)
    slot = ReplaySlot(1024)
    slot.key = 'shape'
    slot.owner_refs = (weakref.ref(weight),)
    del weight
    assert slot.run('shape', torch.device('cpu'), {}, lambda _: pytest.fail('dead owner')) is None
    assert slot.disabled and slot.key is None
    slot = ReplaySlot(1024)
    slot.key = 'shape'
    assert slot.run('other', torch.device('cpu'), {}, lambda _: pytest.fail('changed shape')) is None
    assert slot.disabled and slot.key is None


def test_ineligible_call_discards_previous_slot():
    from backend import resident_denoiser_graph as graph
    slot = ReplaySlot(1024)
    slot.key = 'shape'
    token = graph._SLOT.set(slot)
    try:
        graph.discard_resident_graph()
        assert slot.disabled and slot.key is None
    finally:
        graph._SLOT.reset(token)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_warmup_oom_disables_optional_capture_and_allows_eager_call():
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.mem_get_info(device)[0] < 768 * 1024**2:
        pytest.skip("insufficient graph headroom")
    slot = ReplaySlot(128 * 1024**2)
    x = torch.ones(2, 16, device=device)
    def invoke(values):
        values["x"].clone().add_(1)
        raise torch.cuda.OutOfMemoryError("simulated optional warmup failure")
    try:
        with torch.no_grad():
            assert slot.run("shape", device, {"x": x}, invoke) is None
            assert slot.disabled and slot.key is None and slot.graph is None
            torch.testing.assert_close(x + 1, torch.full_like(x, 2))
    finally:
        slot.clear()

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_graph_result_clone_oom_transfers_ownership_and_retires(monkeypatch):
    from backend import resident_denoiser_graph as graph
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.mem_get_info(device)[0] < 1024**3:
        pytest.skip("insufficient graph headroom")
    slot = ReplaySlot(512 * 1024**2)
    x = torch.ones(2, 16, device=device)
    def invoke(values):
        return values["x"] * 2 + 1
    def fail_clone(value):
        raise torch.cuda.OutOfMemoryError("simulated graph result allocation failure")
    try:
        with torch.no_grad():
            first = slot.run("shape", device, {"x": x}, invoke)
            if first is None or slot.disabled:
                pytest.skip("conservative graph budget")
            x.fill_(2)
            monkeypatch.setattr(graph, "clone_graph_output", fail_clone)
            second = slot.run("shape", device, {"x": x}, invoke)
            assert slot.disabled and slot.graph is None and slot.output is None
            x.fill_(3)
            torch.testing.assert_close(first, torch.full_like(x, 3))
            torch.testing.assert_close(second, torch.full_like(x, 5))
            assert slot.run("shape", device, {"x": x}, invoke) is None
    finally:
        slot.clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_native_stage_capture_body_oom_retries_only_after_clean_exit():
    device = torch.device("cuda",torch.cuda.current_device())
    if torch.cuda.mem_get_info(device)[0] < 1024**3:
        pytest.skip("insufficient graph headroom")
    slot = ReplaySlot(128*1024**2)
    slot.partial_native_stage = True
    x = torch.ones((2,16),device=device)
    def invoke(values):
        result = values["x"] + 2
        if torch.cuda.is_current_stream_capturing():
            # A Python-injected typed error does not itself invalidate the
            # CUDA capture; test the normal end_capture recovery boundary.
            raise torch.cuda.OutOfMemoryError("injected capture body OOM")
        return result
    try:
        with torch.no_grad():
            first = slot.run("native",device,{"x":x},invoke)
            if slot.disabled or first is None:
                pytest.skip("conservative warmup admission declined")
            torch.testing.assert_close(first,x+2)
            assert slot.run("native",device,{"x":x},invoke) is None
            assert slot.disabled and slot.graph is None
            torch.testing.assert_close(invoke({"x":x}),x+2)
    finally:
        slot.clear()
