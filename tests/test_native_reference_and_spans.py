import torch

from backend.moss_reference_tier import MIB, host_reference_admitted
from backend.sampling.host_invariants import payload
from backend.sampling.invariant_cache import (
    invariant_revision, sampling_invariant_scope, stable_vision_source,
)
from backend.stage_runtime import StageDispatch


def test_moss_host_reference_budget():
    assert host_reference_admitted(32 * MIB, 512 * MIB, True, 512 * MIB)
    assert not host_reference_admitted(257 * MIB, 0, True, 512 * MIB)
    assert not host_reference_admitted(31 * MIB, 0, True, 512 * MIB)
    assert not host_reference_admitted(32 * MIB, 0, False, 512 * MIB)
    assert not host_reference_admitted(32 * MIB, 1024 * MIB, True, 512 * MIB)


def test_vision_source_must_remain_exact_and_versioned():
    source = torch.ones((1, 3, 4))
    model = object()
    with sampling_invariant_scope(1024), invariant_revision(("revision", 1)):
        stamp = stable_vision_source(model, source)
        assert stamp is not None
        assert stable_vision_source(model, source) == stamp
        assert stable_vision_source(model, source.clone()) is None
        source.add_(1)
        assert stable_vision_source(model, source) is None
    with sampling_invariant_scope(1024), invariant_revision(("revision", 2)):
        assert stable_vision_source(model, source) is not None


def test_wan_i2v_pairs_are_audited_host_payloads():
    pair = (torch.zeros((1, 4, 8)), torch.ones((1, 4, 8)))
    for kind in ("wan_i2v_text_kv", "wan_vision_kv"):
        key = (None, None, None, kind, None, None, None, None, None, None)
        assert payload(key, pair, torch.device("cpu")) is not None
        assert payload(key, (pair[0], pair[0]), torch.device("cpu")) is None


def test_span_dispatch_advances_only_on_success():
    blocks = tuple(object() for _ in range(3))
    dispatch = StageDispatch(tuple((str(i), block) for i, block in enumerate(blocks)))
    result = object()
    assert dispatch.try_graph(blocks[0], None, lambda _: None, count=2) is None
    assert dispatch.next_index == 0
    assert dispatch.try_graph(blocks[0], None, lambda _: result, count=4) is None
    assert dispatch.next_index == 0
    assert dispatch.try_graph(blocks[0], None, lambda _: result, count=2) is result
    assert dispatch.next_index == 2
    assert dispatch.try_graph(blocks[1], None, lambda _: result) is None
    assert dispatch.try_graph(blocks[2], None, lambda _: result) is result
    assert dispatch.next_index == 3
