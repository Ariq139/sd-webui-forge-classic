"""Merge regression: the accelerator-specific minimum must not be overwritten."""
import ast
import sys
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "modules" / "errors.py"


def run_version_check(monkeypatch, torch_version, capability):
    source = ast.parse(SOURCE.read_text(encoding="utf8"))
    function = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "check_versions")
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    printed = []
    namespace = {"print_error_explanation": printed.append}
    exec(compile(module, str(SOURCE), "exec"), namespace)
    cuda = SimpleNamespace(is_available=lambda: True,
                           get_device_properties=lambda: SimpleNamespace(major=capability))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__=torch_version, cuda=cuda))
    monkeypatch.setitem(sys.modules, "gradio", SimpleNamespace(__version__="5.29.0"))
    namespace["check_versions"]()
    return printed


def test_sm86_requires_torch_2_15_after_upstream_merge(monkeypatch):
    assert run_version_check(monkeypatch, "2.14.0", 8)
    assert not run_version_check(monkeypatch, "2.15.0", 8)


def test_older_gpu_keeps_lower_supported_minimum(monkeypatch):
    assert not run_version_check(monkeypatch, "2.10.0", 7)
    assert run_version_check(monkeypatch, "2.9.0", 7)
