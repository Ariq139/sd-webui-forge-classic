import json
from types import SimpleNamespace

import pytest
import torch

from backend.residency_policy import fresh_load_order, hot_krea_load_order, load_plan, model_signature, trace_plan


def _event(name, cat, ts, dur, **args):
    return dict(name=name, cat=cat, ts=ts, dur=dur, ph="X", pid=1, tid=2, args=args)


def test_trace_requires_unique_gpu_correlation_and_cpu_range():
    signature = "a" * 64
    events = [_event("forge::residency_model::" + signature, "user_annotation", 0, 1),
              _event("forge::weight_transfer::layer::weight", "user_annotation", 10, 20),
              _event("cudaMemcpyAsync", "cuda_runtime", 12, 1, correlation=1),
              _event("Memcpy HtoD (Pinned -> Device)", "gpu_memcpy", 100, 4, correlation=1, bytes=64),
              _event("cudaMemcpyAsync", "cuda_runtime", 15, 2, correlation=2),
              _event("Memcpy HtoD (Pageable -> Device)", "gpu_memcpy", 110, 8, correlation=2, bytes=128),
              _event("cudaMemcpyAsync", "cuda_runtime", 16, 1, correlation=3),
              _event("cudaMemcpyAsync", "cuda_runtime", 17, 1, correlation=3),
              _event("Memcpy HtoD", "gpu_memcpy", 120, 99, correlation=3, bytes=999),
              _event("cudaMemcpyAsync", "cuda_runtime", 31, 1, correlation=4),
              _event("Memcpy HtoD", "gpu_memcpy", 130, 99, correlation=4, bytes=999)]
    assert trace_plan({"traceEvents": events}) == {"schema": 1, "model_signature": signature,
        "modules": {"layer": {"copies": 2, "bytes": 192, "gpu_us": 12.0}}}
    with pytest.raises(ValueError):
        trace_plan({"traceEvents": events[1:]})
    # Ambiguous overlapping CPU ranges are not attributed.
    events.append(_event("forge::weight_transfer::other::weight", "user_annotation", 11, 3))
    assert trace_plan({"traceEvents": events})["modules"] == {}


def test_fresh_order_preserves_exact_scratch_size_sequence_and_unknown_groups():
    def entry(name, offload, size):
        return (offload, size, "diffusion_model." + name,
                SimpleNamespace(parameters_manual_cast=True), {"weight": torch.empty(1)})
    loading = [entry("z", 40, 20), entry("a", 40, 20), entry("y", 20, 10), entry("b", 20, 10)]
    def measured(us):
        return {"copies": 3, "bytes": 100, "gpu_us": us}
    evidence = {"a": measured(9), "z": measured(2), "b": measured(50)}
    ordered = fresh_load_order(loading, evidence)
    assert [item[2] for item in ordered] == ["diffusion_model.a", "diffusion_model.z", "diffusion_model.y", "diffusion_model.b"]
    assert [item[:2] for item in ordered] == [item[:2] for item in loading]
    loading[0][3].forge_patched_weights = True
    assert fresh_load_order(loading, evidence) is loading


def test_plan_structure_matches_and_malformed_plan_declines(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"schema": 1, "model_signature": model_signature(model), "modules": {"0": {"copies": 2}}}))
    assert load_plan(path, model) == {"0": {"copies": 2}}
    assert load_plan(path, torch.nn.Sequential(torch.nn.Linear(3, 2))) is None
    path.write_text("not json")
    assert load_plan(path, model) is None



def test_hot_krea_ties_keep_scratch_order_and_decline_live_models():
    def entry(name, offload, size):
        return (offload, size, "diffusion_model." + name,
                SimpleNamespace(parameters_manual_cast=True), {"weight": torch.empty(1)})
    loading = [entry("txtfusion.0", 40, 20), entry("blocks.0", 40, 20),
               entry("txtmlp.0", 20, 10), entry("blocks.1", 20, 10)]
    ordered = hot_krea_load_order(loading)
    assert [item[2] for item in ordered] == [
        "diffusion_model.blocks.0", "diffusion_model.txtfusion.0",
        "diffusion_model.blocks.1", "diffusion_model.txtmlp.0"]
    assert [item[:2] for item in ordered] == [item[:2] for item in loading]
    loading[0][3].forge_patched_weights = True
    assert hot_krea_load_order(loading) is loading
