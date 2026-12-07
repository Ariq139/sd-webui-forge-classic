from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

from backend.stage_runtime import StageDispatch, run_stage, _ACTIVE


def test_dispatch_preserves_kwargs_and_actual_stage_order():
    first = Mock(return_value="first")
    second = Mock(return_value="second")
    pipe = Mock()
    pipe.run_on.side_effect = ["a", "b"]
    runtime = StageDispatch([("double.0", first), ("single.0", second)], pipeline=pipe)
    x = SimpleNamespace(device="cuda:0")
    token = _ACTIVE.set(runtime)
    try:
        assert run_stage(first, x, img=x, vec=1) == "a"
        assert run_stage(second, x, x, other=2) == "b"
    finally:
        _ACTIVE.reset(token)
    assert pipe.run_on.call_args_list[0].args == (0, "cuda:0")
    assert pipe.run_on.call_args_list[0].kwargs == {"img": x, "vec": 1}
    first.assert_not_called()
    assert run_stage(first, x, img=x) == "first"


def test_out_of_order_dispatch_drains_and_preserves_normal_call():
    first, second = Mock(), Mock(return_value="fallback")
    pipe = Mock()
    pipe.specs = {1: SimpleNamespace(device="cuda:1")}
    runtime = StageDispatch([("a", first), ("b", second)], pipeline=pipe)
    x = SimpleNamespace(device="cuda:1")
    assert runtime.run(second, x, x) == "fallback"
    pipe.drain.assert_called_once_with("cuda:1")
    pipe.run_on.assert_not_called()
    assert runtime.disabled
    second.assert_called_once_with(x)


def test_single_device_prefetch_uses_actual_activation_dtype():
    block = Mock(return_value="output")
    prefetch = Mock(device="cuda:0")
    prefetch.compute_scope.return_value = nullcontext()
    runtime = StageDispatch([("a", block)], prefetch=prefetch)
    x = SimpleNamespace(device="cuda:0", dtype="bf16")
    assert runtime.run(block, x, x) == "output"
    prefetch.stage_ahead.assert_called_once_with((block,), 0, "bf16")
    prefetch.discard.assert_called_once_with(block)


def test_fixed_stages_not_in_shard_plan_use_original_path():
    fixed = Mock(return_value="fixed")
    stage = Mock()
    pipe = Mock()
    runtime = StageDispatch([("pixel_blocks.0", stage)], pipeline=pipe)
    x = SimpleNamespace(device="cuda:0")
    assert runtime.run(fixed, x, x) == "fixed"
    assert runtime.next_index == 0 and not runtime.disabled
    pipe.run_on.assert_not_called()
