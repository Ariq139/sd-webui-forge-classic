import sys
from types import SimpleNamespace

import torch

from backend.stage_architectures import has_legacy_prefetch, ordered_stages, residency_prefixes, stage_roots


def native(monkeypatch, module, name, **fields):
    cls = type(name, (torch.nn.Module,), {"__module__": module})
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(**{name: cls}))
    model = cls()
    for key, value in fields.items():
        setattr(model, key, value)
    return model


def blocks(n):
    return torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(n))


def test_flux_two_groups_and_exact_class(monkeypatch):
    model = native(monkeypatch, "backend.nn.flux", "IntegratedFluxTransformer2DModel",
                   double_blocks=blocks(2), single_blocks=blocks(1))
    assert [name for name, _ in ordered_stages(model)] == ["double_blocks.0", "double_blocks.1", "single_blocks.0"]
    assert residency_prefixes(model) == ("double_blocks.", "single_blocks.")
    assert has_legacy_prefetch(model)
    assert not stage_roots(type("Extension", (type(model),), {})())


def test_unet_middle_is_one_stage(monkeypatch):
    model = native(monkeypatch, "backend.nn.unet", "IntegratedUNet2DConditionModel",
                   input_blocks=blocks(1), middle_block=torch.nn.Sequential(*blocks(2)), output_blocks=blocks(2))
    assert [name for name, _ in ordered_stages(model)] == ["input_blocks.0", "middle_block", "output_blocks.0", "output_blocks.1"]
    assert not has_legacy_prefetch(model)


def test_pid_fixed_patch_stages_do_not_change_shard_order(monkeypatch):
    model = native(monkeypatch, "backend.nn.pixeldit.pid", "PidNet", patch_blocks=blocks(2), pixel_blocks=blocks(1))
    assert [name for name, _ in ordered_stages(model)] == ["pixel_blocks.0"]
    assert [name for name, _ in ordered_stages(model, include_fixed=True)] == ["patch_blocks.0", "patch_blocks.1", "pixel_blocks.0"]
    assert residency_prefixes(model) == ("patch_blocks.", "pixel_blocks.")


def test_duplicate_stages_and_unknown_models_decline(monkeypatch):
    model = native(monkeypatch, "backend.nn.wan", "WanModel", blocks=blocks(1))
    model.blocks.append(model.blocks[0])
    assert not ordered_stages(model)
    assert not ordered_stages(torch.nn.Module())
