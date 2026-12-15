"""Source-level regression: placement must not shadow its timing context."""
import ast
from pathlib import Path


def test_load_timing_not_shadowed():
    source = Path(__file__).resolve().parents[1] / "backend" / "patcher" / "base.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    patcher = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ModelPatcher")
    load = next(node for node in patcher.body if isinstance(node, ast.FunctionDef) and node.name == "load")
    assert not any(isinstance(node, ast.Name) and node.id == "phase" and isinstance(node.ctx, ast.Store)
                   for node in ast.walk(load))
