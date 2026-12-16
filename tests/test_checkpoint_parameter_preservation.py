"""Exercise the actual UI update function without importing model runtimes."""
import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace


class CheckpointParameterTests(unittest.TestCase):
    def updates(self, checkpoint=None, cfg=(6, 3, 4), supported=True):
        path = Path(__file__).resolve().parents[1] / "modules_forge" / "main_entry.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "on_preset_change")
        opts = SimpleNamespace(sd_checkpoint_dropdown_use_short=False)
        caps = dict.fromkeys(("txt2img", "img2img", "hires", "cfg", "negative_prompt",
                              "txt2img_batch_count", "img2img_batch_count", "txt2img_batch_size",
                              "img2img_batch_size", "img2img_denoising", "standard_sampling"), True)
        if not supported:
            caps.update(cfg=False, negative_prompt=False, txt2img_batch_count=False)
        env = dict(math=math, shared=SimpleNamespace(opts=opts),
                   shared_items=SimpleNamespace(list_checkpoint_tiles=lambda *_: ["model"]),
                   checkpoint_choices=lambda *args: ["model"],
                   checkpoint_value_for_preset=lambda *args: "model",
                   get_capabilities=lambda *args: caps,
                   PresetArch=SimpleNamespace(flux=SimpleNamespace(name="flux"), ltx2=SimpleNamespace(name="ltx2"),
                                              ideogram=SimpleNamespace(name="ideogram")),
                   use_shift=lambda _: False, use_distill=lambda _: False, is_video=lambda _: 1,
                   NATIVE_PIPELINE_PRESETS=set(), checkpoint_label=lambda _: "Checkpoint",
                   module_dropdown_update=lambda _: {}, vram_mode_update=lambda **_: {},
                   gr=SimpleNamespace(update=lambda **kw: kw, skip=lambda: {}))
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), env)
        return env["on_preset_change"]("sd", checkpoint, apply_global=False, current_cfg=cfg)

    def test_checkpoint_keeps_current_generation_values(self):
        result = self.updates("model")
        self.assertEqual(len(result), 31)
        self.assertFalse(any("value" in update for update in result[4:]))
        self.assertTrue(result[8]["interactive"])
        self.assertTrue(result[9]["interactive"])
        self.assertTrue(result[10]["interactive"])

    def test_new_preset_applies_defaults(self):
        result = self.updates()
        self.assertEqual(result[4]["value"], 20)
        self.assertEqual(result[17]["value"], 1024)

    def test_capability_constraints_still_force_values(self):
        result = self.updates("model", supported=False)
        self.assertEqual(result[21]["value"], 1.0)
        self.assertFalse(result[8]["interactive"])
        self.assertEqual(result[29]["value"], 1)

    def test_invalid_cfg_inputs_do_not_break_checkpoint_switch(self):
        result = self.updates("model", cfg=(None, float("nan"), "invalid"))
        self.assertFalse(result[8]["interactive"])
        self.assertNotIn("value", result[21])


if __name__ == "__main__":
    unittest.main()
