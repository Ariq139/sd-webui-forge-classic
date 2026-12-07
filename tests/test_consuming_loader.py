import gc
import weakref

import pytest
import torch

from backend.consuming_loader import can_consume, consume_state_dict


def test_matches_native_loader_and_releases_completed_source_subtree():
    model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.Linear(32, 8))
    expected = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.Linear(32, 8))
    state = {k: torch.randn_like(v) for k, v in model.state_dict().items()}
    expected.load_state_dict(state)
    source = weakref.ref(state["0.weight"])
    visits = []

    def normalize(key, value):
        if key == "1.weight":
            gc.collect()
            visits.append(source() is None)
        return value

    assert consume_state_dict(model, state, normalize=normalize) == ([], [])
    assert state == {} and visits == [True]
    for a, b in zip(model.parameters(), expected.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_meta_assignment_and_missing_unexpected_keys_match_native():
    model = torch.nn.Sequential(torch.nn.Linear(4, 3, device="meta"), torch.nn.Linear(3, 2, device="meta"))
    other = torch.nn.Sequential(torch.nn.Linear(4, 3, device="meta"), torch.nn.Linear(3, 2, device="meta"))
    state = {"0.weight": torch.randn(3, 4), "0.bias": torch.randn(3),
             "1.weight": torch.randn(2, 3), "surplus": torch.ones(1)}
    expected = other.load_state_dict(state, strict=False, assign=True)
    assert consume_state_dict(model, state, assign=True) == tuple(expected)
    torch.testing.assert_close(model[0].weight, other[0].weight)
    assert model[1].bias.is_meta and not model[0].weight.is_meta


def test_custom_child_loader_and_size_errors():
    class Child(torch.nn.Linear):
        def _load_from_state_dict(self, state_dict, prefix, *args):
            if prefix + "renamed" in state_dict:
                state_dict[prefix + "weight"] = state_dict.pop(prefix + "renamed")
            return super()._load_from_state_dict(state_dict, prefix, *args)
    model = torch.nn.Sequential(Child(4, 3))
    weight = torch.randn(3, 4)
    assert consume_state_dict(model, {"0.renamed": weight, "0.bias": torch.zeros(3)}) == ([], [])
    torch.testing.assert_close(model[0].weight, weight)
    with pytest.raises(RuntimeError, match="size mismatch"):
        consume_state_dict(model, {"0.weight": torch.zeros(4, 4)})


def test_existing_load_hooks_keep_native_path():
    model = torch.nn.Linear(4, 3)
    handle = model.register_load_state_dict_post_hook(lambda *args: None)
    state = dict(model.state_dict())
    assert not can_consume(model, state)
    with pytest.raises(ValueError):
        consume_state_dict(model, state)
    assert state
    handle.remove()
    assert can_consume(model, state)
