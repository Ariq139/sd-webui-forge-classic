"""Selected styles must use the just-saved prompt without re-selection.

Runs the real StyleDatabase and save_style methods without loading Gradio,
GPU dependencies, or the full WebUI process.
"""
import ast
import csv
import os
import shutil
import threading
import typing
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]


def _source_defs(path, names):
    tree = ast.parse(path.read_text(encoding="utf8"))
    nodes = [node for node in tree.body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    return compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), "exec")


def test_editing_already_selected_style_updates_next_generation_and_infinite_reload(tmp_path):
    namespace = {
        "Path": Path,
        "typing": typing,
        "csv": csv,
        "os": os,
        "shutil": shutil,
        "threading": threading,
        "errors": SimpleNamespace(report=lambda *a, **kw: None),
    }
    exec(_source_defs(ROOT / "modules" / "styles.py", {
        "PromptStyle", "apply_styles_to_prompt", "StyleDatabase"
    }), namespace)
    db = namespace["StyleDatabase"]([str(tmp_path / "styles.csv")])
    namespace.update({
        "styles": SimpleNamespace(PromptStyle=namespace["PromptStyle"]),
        "shared": SimpleNamespace(prompt_styles=db),
        "gr": SimpleNamespace(update=lambda **kw: kw),
    })
    exec(_source_defs(ROOT / "modules" / "ui_prompt_styles.py", {"save_style"}), namespace)

    save = namespace["save_style"]
    selected = ["same-name"]
    save("same-name", "old style", "old negative")
    assert db.apply_styles_to_prompt("subject", selected) == "subject, old style"

    save("same-name", "new style, {prompt}", "new negative")
    assert db.apply_styles_to_prompt("subject", selected) == "new style, subject"
    assert db.apply_negative_styles_to_prompt("background", selected) == "background, new negative"
    assert "old style" not in db.apply_styles_to_prompt("subject", selected)

    # Infinite generation reloads the CSV once per cycle. The just-edited
    # style must survive the round trip, not revert to its prior definition.
    db.reload()
    assert db.apply_styles_to_prompt("subject", selected) == "new style, subject"
    assert db.apply_negative_styles_to_prompt("background", selected) == "background, new negative"


def test_style_save_and_refresh_bypass_generation_queue():
    # Infinite generation holds the GPU job queue; Save must still be able to
    # commit its edited CSV before the next reload cycle.
    source = ast.parse((ROOT / "modules" / "ui_prompt_styles.py").read_text(encoding="utf8"))
    ui = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "UiPromptStyles")
    init = next(n for n in ui.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    event = next(
        n for n in ast.walk(init)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "click"
        and isinstance(n.func.value, ast.Attribute) and n.func.value.attr == "save"
    )
    queue = next((kw.value for kw in event.keywords if kw.arg == "queue"), None)
    js = next((kw.value for kw in event.keywords if kw.arg == "_js"), None)
    assert isinstance(queue, ast.Constant) and queue.value is False
    assert isinstance(js, ast.JoinedStr) and "forgeStyleSaveInputs" in ast.unparse(js)
    refresh = next(
        n for n in ast.walk(init)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "then"
        and n.func.value is event
    )
    refresh_queue = next((kw.value for kw in refresh.keywords if kw.arg == "queue"), None)
    assert isinstance(refresh_queue, ast.Constant) and refresh_queue.value is False
