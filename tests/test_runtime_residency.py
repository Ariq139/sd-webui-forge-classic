from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from backend.runtime_residency import (
    adaptive_resident_set, begin_transfer, capture_residency,
    runtime_evidence, sampling_residency_scope,
)


def row(name, size, scratch=None, *, manual=True, device="cpu", patched=False):
    m = SimpleNamespace(forge_patched_weights=patched)
    if manual:
        m.parameters_manual_cast = True
    p = SimpleNamespace(device=SimpleNamespace(type=device))
    return (size if scratch is None else scratch, size, "diffusion_model." + name, m, {"weight": p})


def test_runtime_swap_across_sizes_respects_baseline_reserve():
    rows = [row("blocks.a", 40), row("blocks.b", 30, 40), row("blocks.c", 20), row("fixed", 5, manual=False)]
    # Baseline: a + c + fixed, b offloaded. Replacing a by b saves
    # measured transfer service and preserves both resource ceilings.
    assert adaptive_resident_set(rows, {"blocks.a": 1., "blocks.b": 4.}, 109, 0) == frozenset({
        "diffusion_model.blocks.b", "diffusion_model.blocks.c", "diffusion_model.fixed"})


def test_runtime_swap_does_not_touch_unknown_or_nonmanual_or_live_weights():
    rows = [row("blocks.a", 40), row("blocks.b", 30, 40), row("blocks.c", 20)]
    assert adaptive_resident_set(rows, {"blocks.b": 9.}, 109, 0) is None
    assert adaptive_resident_set(rows, {"blocks.a": 1., "blocks.b": 1.1}, 109, 0) is None
    rows[0][3].forge_patched_weights = True
    assert adaptive_resident_set(rows, {"blocks.a": 1., "blocks.b": 4.}, 109, 0) is None
    rows = [row("blocks.a", 40, device="cuda"), row("blocks.b", 30), row("blocks.c", 20)]
    assert adaptive_resident_set(rows, {"blocks.a": 1., "blocks.b": 4.}, 109, 0) is None


def test_runtime_swap_cannot_increase_scratch_or_resident_bytes():
    rows = [row("blocks.a", 40, 100), row("blocks.b", 30, 80), row("fixed", 5, manual=False)]
    # With a resident, evicting it would increase the offload reserve to 100.
    assert adaptive_resident_set(rows, {"blocks.a": 1., "blocks.b": 10.}, 145, 0) is None
    rows = [row("blocks.a", 40, 70), row("blocks.b", 50, 60)]
    assert adaptive_resident_set(rows, {"blocks.a": 1., "blocks.b": 10.}, 135, 0) is None


def test_shared_parameters_reject_adaptive_plan():
    rows = [row("blocks.a", 40), row("blocks.b", 30, 40), row("blocks.c", 20)]
    rows[1][4]["weight"] = rows[0][4]["weight"]
    assert adaptive_resident_set(rows, {"blocks.a": 1., "blocks.b": 4.}, 109, 0) is None


class Event:
    ready = True

    def __init__(self, **kwargs):
        self.stream = None

    def record(self, stream):
        self.stream = stream

    def query(self):
        return self.ready

    def elapsed_time(self, end):
        assert self.stream is end.stream
        return 2.5


def test_capture_only_consumed_completed_copies_and_revision():
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
    module = model.blocks[0]
    device, stream = torch.device("cuda:0"), object()
    with patch.object(torch.cuda, "Event", Event), sampling_residency_scope() as session:
        assert begin_transfer(module, device, stream) is None
        with capture_residency(model, device, "a"):
            ticket = begin_transfer(module, device, stream)
            assert begin_transfer(module, device, stream) is None
            ticket.finish()  # unused speculative copy
        assert not session.pending and not runtime_evidence(model, device, "a")
        Event.ready = False
        with capture_residency(model, device, "a"):
            ticket = begin_transfer(module, device, stream)
            ticket.finish()
            ticket.accept()
        assert len(session.pending) == 1 and not runtime_evidence(model, device, "a")
        Event.ready = True
        with capture_residency(model, device, "a"):
            ticket = begin_transfer(module, device, stream)
            ticket.finish()
            ticket.accept()
        assert runtime_evidence(model, device, "a") == {"blocks.0": 2.5}
        assert not runtime_evidence(model, device, "b")
        assert not runtime_evidence(model, torch.device("cuda:1"), "a")
        with pytest.raises(RuntimeError), capture_residency(model, device, "b"):
            ticket = begin_transfer(module, device, stream)
            ticket.finish()
            ticket.accept()
            raise RuntimeError("forward failed")
        assert not runtime_evidence(model, device, "b")
        with capture_residency(model, device, "b"):
            with capture_residency(model, device, "b"):
                assert begin_transfer(module, device, stream) is None
            assert begin_transfer(module, device, stream) is not None
    assert not session.pending and begin_transfer(module, device, stream) is None


def test_generic_stage_prefixes_only_change_admitted_modules():
    rows = [row("double_blocks.a", 40), row("single_blocks.b", 30, 40), row("single_blocks.c", 20), row("fixed", 5, manual=False)]
    evidence = {"double_blocks.a": 1., "single_blocks.b": 4.}
    assert adaptive_resident_set(rows, evidence, 109, 0) is None
    assert adaptive_resident_set(rows, evidence, 109, 0, ("double_blocks.", "single_blocks.")) == frozenset({
        "diffusion_model.single_blocks.b", "diffusion_model.single_blocks.c", "diffusion_model.fixed"})


def test_residency_values_exposed_wait_over_copy_service():
    from backend.runtime_residency import transfer_cost
    assert transfer_cost(6.0, 0.0) < transfer_cost(2.0, 1.5)
    assert transfer_cost(3.0) == 3.0
    assert transfer_cost(3.0, float("nan")) is None
    assert transfer_cost(3.0, -1.0) is None


def test_capture_records_wait_events_on_consumer_not_copy_stream():
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
    device, copy, consumer = torch.device("cuda:0"), object(), object()
    with patch.object(torch.cuda, "Event", Event), sampling_residency_scope():
        for _ in range(2):
            with capture_residency(model, device, "wait"):
                ticket = begin_transfer(model.blocks[0], device, copy)
                ticket.finish()
                start = ticket.begin_wait(consumer)
                assert start.stream is consumer
                ticket.accept(start, consumer)
        assert runtime_evidence(model, device, "wait") == {"blocks.0": 2.625}


def test_placement_proxy_only_for_baseline_resident_not_unmeasured_incoming():
    rows = [row("blocks.a", 40), row("blocks.b", 30, 40), row("blocks.c", 20), row("fixed", 5, manual=False)]
    assert adaptive_resident_set(rows, {"blocks.b": 4.}, 109, 0, placement={"blocks.a": 1.}) == frozenset({
        "diffusion_model.blocks.b", "diffusion_model.blocks.c", "diffusion_model.fixed"})
    assert adaptive_resident_set(rows, {"blocks.a": 1.}, 109, 0, placement={"blocks.b": 4.}) is None


def test_placement_samples_repeat_and_are_revision_scoped():
    from backend.runtime_residency import placement_evidence, record_placement_samples
    model = torch.nn.Module()
    a, b = Event(), Event()
    a.record(None)
    b.record(None)
    record_placement_samples(model, "cuda:0", "a", [("blocks.a", a, b)])
    assert not placement_evidence(model, "cuda:0", "a")
    record_placement_samples(model, "cuda:0", "a", [("blocks.a", a, b)])
    assert placement_evidence(model, "cuda:0", "a") == {"blocks.a": 3.125}
    assert not placement_evidence(model, "cuda:1", "a")
    assert not placement_evidence(model, "cuda:0", "b")
