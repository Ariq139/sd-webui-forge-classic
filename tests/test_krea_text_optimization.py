"""CPU checks for Krea's scoped placement, raw cache and hybrid tool."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from backend.placement_scope import (applied_scope, build_scope, excluded,
                                     move_active_subtrees, placement_scope,
                                     placement_size, requested_scope)
from backend.text_processing.krea_text_cache import KreaPromptCache
from tools.krea_hybrid_encoder import (marker, mix_projection, parse_layers,
                                       read_source, write_output)

ROOT = Path(__file__).resolve().parents[1]


def size_of(module):
    return sum(t.numel() * t.element_size() for t in module.state_dict().values())


def toy():
    root = torch.nn.Module()
    root.language = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    root.visual = torch.nn.Linear(4, 4)
    return root


def test_scope_excludes_only_unneeded_subtrees_and_accounts_bytes():
    root = toy()
    scope = build_scope(root, ("visual", "language.1"), size_of)
    assert len(scope) == 2
    root._forge_placement_scope = scope
    patcher = SimpleNamespace(model=root, model_size=lambda: size_of(root))
    assert placement_size(patcher) == size_of(root.language[0])
    assert excluded(scope, "visual")
    assert not excluded(scope, "language.0")
    move_active_subtrees(root, "meta", scope)
    assert root.language[0].weight.device.type == "meta"
    assert root.language[1].weight.device.type == "cpu"
    assert root.visual.weight.device.type == "cpu"


def test_scope_rejects_aliases_parent_weights_and_ambiguous_paths():
    root = toy()
    assert build_scope(root, ("language", "language.1"), size_of) == ()
    assert build_scope(root, ("missing",), size_of) == ()
    root.visual.weight = root.language[0].weight
    assert build_scope(root, ("visual",), size_of) == ()
    root = toy()
    root.register_buffer("root_buffer", torch.ones(1))
    assert build_scope(root, ("visual",), size_of) == ()


def test_requested_scope_is_identity_local_and_restores_after_exception():
    root, other = toy(), toy()
    scope = build_scope(root, ("visual",), size_of)
    with placement_scope(root, scope):
        assert requested_scope(root) == scope
        assert requested_scope(other) == ()
        with pytest.raises(RuntimeError):
            with placement_scope(root, ()):
                assert requested_scope(root) == ()
                raise RuntimeError("fixture")
        assert requested_scope(root) == scope
    assert requested_scope(root) == ()


def test_scope_transition_releases_only_target_and_force_full_restores_contract():
    # Test the actual memory-manager function without importing CUDA setup.
    path = ROOT / "backend" / "memory_management.py"
    parsed = ast.parse(path.read_text(encoding="utf-8"))
    fn = next(n for n in parsed.body if isinstance(n, ast.FunctionDef)
              and n.name == "reconcile_placement_scope")
    root, other = toy(), toy()
    scope = build_scope(root, ("visual",), size_of)
    calls = []

    def loaded(model, label):
        def unload():
            calls.append(label)
            return True
        patch = SimpleNamespace(model=model, detach=lambda: calls.append("detach-" + label))
        return SimpleNamespace(model=patch, model_unload=unload)

    first, unrelated = loaded(root, "encoder"), loaded(other, "denoiser")
    tracked = [first, unrelated]
    env = dict(applied_scope=applied_scope, requested_scope=requested_scope,
               current_loaded_models=tracked, logger=SimpleNamespace(info=lambda *_: None))
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), env)
    reconcile = env["reconcile_placement_scope"]
    with placement_scope(root, scope):
        reconcile(first.model)
        assert calls == ["encoder"]
        assert tracked == [unrelated]
        assert applied_scope(root) == scope
        tracked.append(first)
        reconcile(first.model)
        assert calls == ["encoder"]
        reconcile(first.model, force_full_load=True)
        assert applied_scope(root) == ()
        assert tracked == [unrelated]
        assert calls == ["encoder", "encoder"]


def test_raw_cache_reuses_exact_prompts_and_never_aliases_results():
    cache = KreaPromptCache()
    x = torch.ones((2, 12, 2560))
    hits, missing = cache.prepare("revision-a", ["a", "a", "b"])
    assert hits == {} and missing == ["a", "b"]
    cache.remember("a", x)
    x.zero_()
    hits, missing = cache.prepare("revision-a", ["a", "b", "a"])
    assert missing == ["b"]
    assert torch.all(hits["a"] == 1)
    hits["a"].zero_()
    assert torch.all(cache.prepare("revision-a", ["a"])[0]["a"] == 1)
    assert cache.prepare("revision-b", ["a"])[1] == ["a"]
    assert cache.used == 0


def test_prompt_cache_allocation_failure_is_optional(monkeypatch):
    from backend.text_processing.krea_text_cache import KreaPromptCache
    cache = KreaPromptCache()
    value = torch.zeros((2, 12, 2560))
    cache.prepare("revision", ["a"])
    cache.remember("a", value)

    def oom(*args, **kwargs):
        raise torch.OutOfMemoryError("injected cache allocation failure")

    monkeypatch.setattr(torch.Tensor, "clone", oom)
    hits, missing = cache.prepare("revision", ["a", "b"])
    assert hits == {} and missing == ["a", "b"]
    assert cache.used == 0 and not cache.entries
    cache.remember("a", value)
    assert cache.used == 0 and not cache.entries


def test_raw_cache_bound_and_ineligible_input():
    x = torch.zeros((1, 12, 2560), dtype=torch.bfloat16)
    size = x.numel() * x.element_size()
    cache = KreaPromptCache(max_bytes=2 * size, max_entries=2)
    cache.prepare("r", ["a", "b", "c"])
    cache.remember("a", x)
    cache.remember("b", x)
    cache.prepare("r", ["a"])
    cache.remember("c", x)
    assert list(cache.entries) == ["a", "c"]
    assert cache.used == 2 * size
    cache.remember("oversize", torch.zeros((3, 12, 2560), dtype=x.dtype))
    cache.remember("wrong-shape", torch.zeros((1, 12, 128)))
    cache.remember("noncpu", torch.empty((1, 12, 2560), device="meta"))
    assert list(cache.entries) == ["a", "c"]
    cache.prepare(None, ["a"])
    cache.remember("a", x)
    assert cache.entries == {} and cache.used == 0


def test_hybrid_copies_packed_payload_and_replaces_metadata(tmp_path):
    name = "model.layers.0.mlp.down_proj"
    base_path, donor_path, out_path = (tmp_path / n for n in ("int4.safetensors", "int8.safetensors", "mixed.safetensors"))
    base_config = {"format": "asym_w4a8_int8", "group_size": 4}
    donor_config = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
    donor_weight = torch.arange(32, dtype=torch.int8).reshape(4, 8)
    donor_scale = torch.ones((4, 1))
    untouched = torch.arange(3, dtype=torch.float32)
    save_file({name + ".weight": torch.zeros((4, 4), dtype=torch.int8),
               name + ".weight_s_rel": torch.ones((4, 2)),
               name + ".weight_s_channel": torch.ones(4),
               "unrelated": untouched}, str(base_path),
              metadata={"_quantization_metadata": json.dumps({"layers": {"mlp.down_proj": base_config}})})
    save_file({name + ".weight": donor_weight, name + ".weight_scale": donor_scale,
               name + ".comfy_quant": torch.tensor(list(json.dumps(donor_config).encode()), dtype=torch.uint8)},
              str(donor_path))
    before_base, before_donor = base_path.read_bytes(), donor_path.read_bytes()
    base, metadata, layers = read_source(base_path)
    donor, _, donor_layers = read_source(donor_path)
    mix_projection(base, layers, donor, donor_layers, name, (4, 8))
    metadata["_quantization_metadata"] = json.dumps({"layers": layers})
    write_output(out_path, base, metadata)
    result = load_file(str(out_path))
    assert torch.equal(result[name + ".weight"], donor_weight)
    assert torch.equal(result[name + ".weight_scale"], donor_scale)
    assert torch.equal(result["unrelated"], untouched)
    assert name + ".weight_s_rel" not in result and name + ".weight_s_channel" not in result
    parts, _, configs = read_source(out_path)
    assert configs[name] == donor_config
    assert marker(parts[name + ".comfy_quant"]) == donor_config
    assert base_path.read_bytes() == before_base and donor_path.read_bytes() == before_donor
    with pytest.raises(FileExistsError):
        write_output(out_path, base, metadata)


def test_hybrid_rejects_wrong_packed_shape(tmp_path):
    name = "projection"
    base_path, donor_path = tmp_path / "base.safetensors", tmp_path / "donor.safetensors"
    save_file({name + ".weight": torch.zeros((4, 4), dtype=torch.int8),
               name + ".weight_scale": torch.ones(4),
               name + ".comfy_quant": torch.tensor(list(b'{"format":"convrot_w4a4"}'), dtype=torch.uint8)}, str(base_path))
    save_file({name + ".weight": torch.zeros((4, 7), dtype=torch.int8),
               name + ".weight_scale": torch.ones(4),
               name + ".comfy_quant": torch.tensor(list(b'{"format":"int8_tensorwise"}'), dtype=torch.uint8)}, str(donor_path))
    base, _, configs = read_source(base_path)
    donor, _, donor_configs = read_source(donor_path)
    with pytest.raises(ValueError, match="packed geometry"):
        mix_projection(base, configs, donor, donor_configs, name, (4, 8))
    assert base[name + ".weight"].shape == (4, 4)


@pytest.mark.parametrize("bad", ["-1", "0-36", "3-2", "", "one", "2,"])
def test_hybrid_rejects_invalid_layer_selection(bad):
    with pytest.raises(ValueError):
        parse_layers(bad)


def test_hybrid_ranges_are_unique_and_inclusive():
    assert parse_layers("0-3,2,35") == [0, 1, 2, 3, 35]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_optional_weight_only_kernel_matches_fp32_baseline():
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("Ampere or newer required")
    from backend.krea_weight_only_kernel import launch
    torch.manual_seed(42)
    x = torch.randn((2, 17, 128), dtype=torch.float32, device="cuda")
    q = torch.randint(-127, 128, (64, 128), dtype=torch.int8, device="cuda")
    scale = torch.rand((64,), dtype=torch.float32, device="cuda") * 0.01
    bias = torch.randn((64,), dtype=torch.float32, device="cuda")
    result = launch(x, q, scale, bias)
    if result is None:
        pytest.skip("Optional fused path declined this backend/geometry")
    reference = torch.nn.functional.linear(x, q.float()) * scale + bias
    torch.testing.assert_close(result, reference, rtol=3e-3, atol=3e-4)
