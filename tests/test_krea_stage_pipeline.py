from contextlib import nullcontext
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from backend.multi_gpu import krea_stage_pipeline as p


def test_plain_snapshot_and_temporary_call_preserve_original_parameter_and_hooks():
    layer = torch.nn.Linear(2, 2, bias=False).eval()
    original = layer.weight
    observed = []
    layer.register_forward_pre_hook(lambda m, _: observed.append((p.is_temporary_stage(m), m.weight is original)))
    with torch.no_grad():
        source, = p.snapshot_sources(layer)
        assert source.matches(original)
        result = p.invoke_temporary(layer, {"weight": torch.eye(2)}, (torch.tensor([[2., 3.]]),), {})
        assert torch.equal(result, torch.tensor([[2., 3.]]))
        assert layer.weight is original and observed == [(True, False)]
        assert not p.is_temporary_stage(layer)
        original.add_(1)
        assert not source.matches(original)


def test_temporary_call_restores_parameter_after_failure():
    class Failure(torch.nn.Linear):
        def forward(self, x):
            assert p.is_temporary_stage(self)
            raise RuntimeError("injected")
    layer = Failure(2, 2, bias=False).eval()
    original = layer.weight
    with pytest.raises(RuntimeError, match="injected"), torch.no_grad():
        p.invoke_temporary(layer, {"weight": torch.eye(2)}, (torch.zeros(1, 2),), {})
    assert layer.weight is original and not p.is_temporary_stage(layer)


def test_snapshot_rejects_shared_storage_and_views():
    module = torch.nn.Module()
    module.a = torch.nn.Parameter(torch.zeros(4))
    module.b = torch.nn.Parameter(module.a.detach())
    assert p.snapshot_sources(module) is None
    module.b = torch.nn.Parameter(torch.zeros(8)[:4])
    assert p.snapshot_sources(module) is None


def test_staging_charge_and_retirement_are_device_local():
    a, b = torch.device("cuda:0"), torch.device("cuda:1")
    pipe = p.StagePipeline([], {})
    pending = SimpleNamespace(device=a, size=10, ready=Mock())
    retired_a, retired_b = SimpleNamespace(device=a, size=20), SimpleNamespace(device=b, size=40)
    done_a, done_b = Mock(), Mock()
    done_a.query.return_value = False
    done_b.query.return_value = False
    pipe.pending[0] = pending
    pipe.retired = [(retired_a, done_a), (retired_b, done_b)]
    pipe.reap()
    assert pipe.charged(a) == 30 and pipe.charged(b) == 40
    pipe.drain(a)
    pending.ready.synchronize.assert_called_once()
    done_a.synchronize.assert_called_once()
    done_b.synchronize.assert_not_called()
    assert pipe.charged(a) == 0 and pipe.charged(b) == 40
    done_b.query.return_value = True
    pipe.reap()
    assert pipe.charged(b) == 0


def test_close_synchronizes_every_copy_stream_before_release():
    a, b = torch.device("cuda:0"), torch.device("cuda:1")
    pipe = p.StagePipeline([], {})
    first, second = Mock(), Mock()
    pipe.streams = {a: first, b: second}
    pipe.pending[0] = object()
    first.synchronize.side_effect = RuntimeError("injected")
    with pytest.raises(RuntimeError, match="injected"):
        pipe.close()
    second.synchronize.assert_called_once()
    assert not pipe.pending and not pipe.streams


def test_model_hook_guard_rejects_callbacks_on_resident_blocks():
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)])
    model.eval()
    pre = model.blocks[1].register_forward_pre_hook(lambda *a: None)
    post = model.blocks[1].register_forward_hook(lambda *a: None)
    spec = p.StageSpec(torch.device("cuda:0"), 64, pre.id, post.id)
    assert p.model_hooks_safe(model, {1: spec})
    external = model.blocks[0].register_forward_hook(lambda *a: None)
    assert not p.model_hooks_safe(model, {1: spec})
    external.remove()
    assert p.model_hooks_safe(model, {1: spec})


def test_stage_and_run_charge_current_copy_before_lookahead(monkeypatch):
    a, b = torch.device("cuda:0"), torch.device("cuda:1")
    specs = {0: p.StageSpec(a, 32, 1, 2), 1: p.StageSpec(a, 32, 3, 4), 2: p.StageSpec(b, 32, 5, 6)}
    blocks = [torch.nn.Linear(2, 2, bias=False).eval() for _ in specs]
    pipe = p.StagePipeline(blocks, specs)
    monkeypatch.setattr(p, "native_stage_safe", lambda block, spec: True)
    monkeypatch.setattr(p.StageCopy, "valid", lambda self, block: True)
    raw = Mock()
    source_part = Mock()
    source_part.numel.return_value = 8
    source_part.element_size.return_value = 4
    source_part.to.return_value = raw
    source = SimpleNamespace(name="weight", parts=(source_part,), rebuild=lambda parts: parts[0])
    monkeypatch.setattr(p, "snapshot_sources", lambda block: (source,))
    monkeypatch.setitem(sys.modules, "backend.memory_management", SimpleNamespace(get_free_memory=lambda device: 1024**3))
    stream = Mock()
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: stream)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    def event():
        result = Mock()
        result.query.return_value = False
        return result
    monkeypatch.setattr(torch.cuda, "Event", event)
    monkeypatch.setattr(p, "invoke_temporary", lambda *args: "result")
    assert pipe.stage(0)
    ready = pipe.pending[0].ready
    assert pipe.charged(a) == 32 and not pipe.stage(1)
    assert pipe.run(0, SimpleNamespace(device=a)) == "result"
    assert not pipe.pending and pipe.charged(a) == 32
    stream.wait_event.assert_called_once_with(ready)
    raw.record_stream.assert_called_once_with(stream)
    assert not pipe.stage(1) and pipe.stage(2)
    assert pipe.charged(b) == 32
    pipe.drain(a)
    assert pipe.charged(a) == 0 and pipe.charged(b) == 32
    assert pipe.stage(1)
    pipe.close()


def test_output_alias_guard_rejects_views_and_unknown_results():
    weight = torch.zeros(4)
    assert p.output_storage_disjoint((torch.ones(4), {"out": torch.ones(2)}), (weight,))
    assert not p.output_storage_disjoint(weight[:2], (weight,))
    assert not p.output_storage_disjoint(object(), (weight,))


def test_completed_stage_pool_excludes_consumed_packed_storage():
    from backend.staging_buffer_pool import StagingBufferPool
    device = torch.device("cpu")
    pool = StagingBufferPool(128)
    pipe = p.StagePipeline([], {}, pools={device: pool})
    dense, packed = torch.zeros(4), torch.zeros(8, dtype=torch.int8)
    sources = (SimpleNamespace(parts=(dense,), packed=False), SimpleNamespace(parts=(packed,), packed=True))
    copy = p.StageCopy(device, 24, sources, {}, (dense, packed), Mock(), reusable=True)
    done = Mock()
    done.query.return_value = False
    pipe.retired = [(copy, done)]
    pipe.reap()
    assert pool.bytes == 0 and pipe.charged(device) == 24
    done.query.return_value = True
    pipe.reap()
    assert pool.bytes == 16 and pipe.charged(device) == 0
    assert pool.take((packed,), device) is None
    assert pool.take((dense,), device)[0] is dense
    pipe.pending[0] = copy
    pipe.close(preserve_pool=True)
    assert pool.take((packed,), device)[0] is packed
    assert pool.take((dense,), device)[0] is dense
