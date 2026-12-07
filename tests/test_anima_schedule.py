import torch

from backend.anima_schedule import FixedSchedule, schedule_evaluation, _EVALUATION


def test_fixed_schedule_stamp_and_scope():
    sigmas = torch.tensor([1.0, .6, .3, 0.0])
    state = FixedSchedule(sigmas, torch.ones(1))
    assert state.bind("owner", 0)
    sigma = sigmas[1] * state.ones
    with schedule_evaluation(state, 1, sigma):
        active = _EVALUATION.get()
        assert active[0] is state and active[1] == 1 and active[2] is sigma
    assert _EVALUATION.get() is None
    sigmas[1] = .5
    assert not state.valid()
    assert state.disabled


def test_fixed_schedule_batched_model_times_and_cache():
    sigmas = torch.tensor([.99, .531, .123, 0.0], dtype=torch.float32)
    ones = torch.ones(1, dtype=torch.float16)
    state = FixedSchedule(sigmas, ones, max_bytes=64)
    expected = torch.stack([(s * ones * 1000).float() for s in sigmas[:-1]])
    actual = state.model_times(lambda x: x * 1000)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    calls = []
    def compute():
        calls.append(True)
        return (torch.ones(3, 4),)
    first = state.compute("mod", (1,), 0, 48, torch.device("cpu"), compute)
    assert first is not None and state.used == 48
    assert state.compute("mod", (1,), 1, 48, torch.device("cpu"), compute) is first
    assert len(calls) == 1
    assert state.compute("second", (1,), 0, 48, torch.device("cpu"), compute) is None
    assert state.lookup("mod", (2,)) is None
    assert state.disabled and state.used == 0 and not state.entries


def test_revision_changes_disable_schedule():
    state = FixedSchedule(torch.tensor([1., .5, 0.]), torch.ones(1))
    assert state.bind(("model", 1), 0)
    assert state.bind(("model", 1), 1)
    assert not state.bind(("model", 2), 1)
    assert state.disabled


def test_inference_schedule_without_version_is_rejected():
    with torch.inference_mode():
        state = FixedSchedule(torch.tensor([1., .5, 0.]), torch.ones(1))
    assert not state.valid()


def test_failed_dependency_invalidates_cached_modulations():
    state = FixedSchedule(torch.tensor([1., .5, 0.]), torch.ones(1))
    assert state.remember("mod", (1,), (torch.ones(2, 2),))
    assert state.lookup("mod", None) is None
    assert state.disabled and state.used == 0


def test_schedule_context_unwinds_on_exception():
    state = FixedSchedule(torch.tensor([1., .5, 0.]), torch.ones(1))
    try:
        with schedule_evaluation(state, 0, torch.ones(1)):
            raise RuntimeError("interrupt")
    except RuntimeError:
        pass
    assert _EVALUATION.get() is None
