"""Regression tests for named preset lifecycle after the Haoming preset merge.

Extract only the editor's pure persistence callbacks: no Gradio server, CUDA,
or global WebUI initialization is required to exercise the real functions.
"""
import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "extensions-builtin" / "forge_presets_editor" / "scripts" / "editor.py"


class FakeOptions:
    def __init__(self):
        self.forge_preset = "xl"
        self.forge_preset_name = "MyXL"
        self.data = {"forge_preset_models": {"MyXL": {"checkpoint": "old.safetensors"}}}
        self.saved = False

    def set(self, key, value):
        self.data[key] = value
        setattr(self, key, value)
        return True

    def save(self, path):
        self.saved = True


def editor_functions(tmp_path):
    source = ast.parse(SOURCE.read_text(encoding="utf8"))
    editor = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "editor_ui")
    selected = {"_read_user_presets", "_new", "_ren", "_del"}
    callbacks = [node for node in editor.body if isinstance(node, ast.FunctionDef) and node.name in selected]
    module = ast.fix_missing_locations(ast.Module(body=callbacks, type_ignores=[]))
    options = FakeOptions()
    namespace = {
        "os": os, "json": json, "presets_dir": str(tmp_path), "config_filename": str(tmp_path / "config.json"),
        "opts": options, "gr": SimpleNamespace(Error=ValueError),
        "ALL_PRESETS": {"MyXL": SimpleNamespace(name="MyXL")},
        "BUILTIN_DEFAULTS": {"SDXL"},
    }
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace, options


def test_named_preset_rename_keeps_architecture_and_updates_active_selection(tmp_path):
    (tmp_path / "user.json").write_text(json.dumps({"name": "MyXL", "arch": "xl"}), encoding="utf8")
    namespace, options = editor_functions(tmp_path)
    namespace["_ren"]("MyXL", "RenamedXL")

    assert json.loads((tmp_path / "user.json").read_text()) == [{"name": "RenamedXL", "arch": "xl"}]
    assert options.forge_preset == "xl"  # architecture must not become the display name
    assert options.forge_preset_name == "RenamedXL"
    assert options.data["forge_preset_models"] == {"RenamedXL": {"checkpoint": "old.safetensors"}}
    assert options.saved


def test_deleting_active_named_preset_resets_name_not_architecture(tmp_path):
    (tmp_path / "user.json").write_text(json.dumps({"name": "MyXL", "arch": "xl"}), encoding="utf8")
    namespace, options = editor_functions(tmp_path)
    namespace["_del"]("MyXL")

    assert json.loads((tmp_path / "user.json").read_text()) == []
    assert options.forge_preset == "xl"
    assert options.forge_preset_name == ""
    assert options.data["forge_preset_models"] == {}
    assert options.saved


def test_new_preset_normalizes_legacy_single_object_user_file(tmp_path):
    (tmp_path / "user.json").write_text(json.dumps({"name": "MyXL", "arch": "xl"}), encoding="utf8")
    (tmp_path / "builtin.json").write_text(json.dumps([{"name": "SDXL", "arch": "xl", "t2i": {}}]), encoding="utf8")
    namespace, _ = editor_functions(tmp_path)
    namespace["_new"]("ExtraXL", "xl")

    saved = json.loads((tmp_path / "user.json").read_text())
    assert [entry["name"] for entry in saved] == ["MyXL", "ExtraXL"]
    assert saved[1]["arch"] == "xl"
