import gc
import weakref

import torch

from backend import performance as perf


def test_module_profile_preserves_aggregate_and_labels_without_ownership():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Identity())
    from backend.residency_policy import model_signature
    signature = model_signature(model)
    owner = weakref.ref(model)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        perf.set_profiler_enabled(True)
        try:
            perf.register_profile_model(model)
            with perf.record_module_region("forge::weight_transfer", model[0], "weight"):
                torch.ones(2)
            del model
            gc.collect()
            assert owner() is None
        finally:
            perf.set_profiler_enabled(False)
    names = {event.key for event in profile.key_averages()}
    assert "forge::residency_model::" + signature in names
    assert "forge::weight_transfer" in names
    assert "forge::weight_transfer::0::weight" in names
    assert not perf._state.module_names


def test_disabled_profile_does_not_enumerate_modules():
    class NoEnumeration:
        def named_modules(self):
            raise AssertionError("profiling disabled")

    perf.set_profiler_enabled(False)
    perf.register_profile_model(NoEnumeration())
    with perf.record_module_region("forge::weight_transfer", NoEnumeration(), "weight"):
        pass
