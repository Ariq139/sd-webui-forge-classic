"""Keep Wan's shift return compatible with generation metadata collection."""
import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "backend" / "diffusion_engine" / "wan.py"


def test_wan_shift_returns_value_to_first_and_hires_metadata():
    # Import the real method without constructing the GPU model.
    tree = ast.parse(SOURCE.read_text(encoding="utf8"))
    original = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Wan")
    method = next(n for n in original.body if isinstance(n, ast.FunctionDef) and n.name == "set_shift")
    standin = ast.ClassDef(
        name="Wan", bases=[ast.Name(id="ForgeDiffusionEngine", ctx=ast.Load())],
        keywords=[], body=[method], decorator_list=[]
    )
    module = ast.fix_missing_locations(ast.Module(body=[standin], type_ignores=[]))

    class FakeEngine:
        def set_shift(self, shift):
            self.applied_shift = shift
            return shift

    namespace = {"ForgeDiffusionEngine": FakeEngine, "refiner_shift": None}
    exec(compile(module, str(SOURCE), "exec"), namespace)

    model = namespace["Wan"]()
    for setting in (5.0, 2.25):
        applied = model.set_shift(setting)
        assert applied == setting
        assert model.applied_shift == setting
        assert namespace["refiner_shift"] == setting
        generation_params = {}
        if applied is not None:
            generation_params["Shift"] = round(applied, 2)
        assert generation_params["Shift"] == setting
