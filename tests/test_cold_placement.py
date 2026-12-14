import torch

from backend.cold_placement import candidate_parent_names, placement_parameters


def legacy(module):
    params = dict(module.named_parameters(recurse=False))
    return params, any(name not in params for name, _ in module.named_parameters(recurse=True))


def test_plain_leaf_and_nested_parent_match_original():
    root = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Sequential(torch.nn.Linear(8, 2)))
    for module in root.modules():
        assert placement_parameters(module) == legacy(module)


def test_shared_parameters_and_empty_children_match_original():
    root = torch.nn.Module()
    root.weight = torch.nn.Parameter(torch.ones(4))
    root.child = torch.nn.Module()
    root.child.weight = root.weight
    root.add_module("empty", None)
    for module in root.modules():
        assert placement_parameters(module) == legacy(module)


def test_custom_recursive_iterator_is_preserved():
    class Custom(torch.nn.Module):
        def named_parameters(self, prefix="", recurse=True, remove_duplicate=True):
            if recurse:
                yield "virtual.weight", self.weight
            else:
                yield "weight", self.weight
    module = Custom()
    module.weight = torch.nn.Parameter(torch.ones(1))
    assert placement_parameters(module) == legacy(module)
    assert placement_parameters(module)[1]


def test_instance_override_is_preserved():
    module = torch.nn.Linear(2, 2)
    original = module.named_parameters
    def overridden(*args, **kwargs):
        yield from original(*args, **kwargs)
        if kwargs.get("recurse", True):
            yield "virtual.weight", module.weight
    module.named_parameters = overridden
    assert placement_parameters(module) == legacy(module)


def test_only_offloaded_projection_parents_are_candidates():
    assert candidate_parent_names({"a.gate", "a.up", "b.attn.q", "root"}) == {"a", "b.attn", ""}
    assert not candidate_parent_names(set())
