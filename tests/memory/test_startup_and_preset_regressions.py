"""CPU contracts for allocator startup, preset transitions and ABI admission."""
import os
import sys
import subprocess
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from modules_forge.allocator_config import ENV_KEYS, allocator_environment, apply_allocator_environment, override_config
from modules.generation.video_workflow import batch_slider_args, frame_range, legacy_video_controls
from backend.quantization.layouts import kitchen_compat


class AllocatorTests(unittest.TestCase):
    def test_profiler_bootstrap_is_torch_free(self):
        code = """
import sys
from importlib.abc import MetaPathFinder
class RejectTorch(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise AssertionError("Early import: " + fullname)
sys.meta_path.insert(0, RejectTorch())
from backend.performance import record_region, record_module_region, register_profile_model
with record_region("disabled"):
    pass
with record_module_region("disabled", object(), "test"):
    pass
register_profile_model(object())
assert "torch" not in sys.modules
"""
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_duplicate_backend_never_survives_override(self):
        config = "backend:native,max_split_size_mb:128,backend:cudaMallocAsync,expandable_segments:True"
        result = override_config(config, "async")
        self.assertEqual(result, "backend:cudaMallocAsync,max_split_size_mb:128")
        self.assertEqual(override_config(result, "async"), result)

    def test_preserve_nested_values_and_replace_allocator(self):
        config = "roundup_power2_divisions:[256:1,512:2,>:8],backend:cudaMallocAsync"
        self.assertEqual(override_config(config, "expandable"),
                         "backend:native,roundup_power2_divisions:[256:1,512:2,>:8],expandable_segments:True")
        self.assertEqual(override_config(config, "native"),
                         "backend:native,roundup_power2_divisions:[256:1,512:2,>:8],expandable_segments:False")
        with self.assertRaises(ValueError):
            override_config("roundup_power2_divisions:[256:1", "async")

    def test_conflicting_aliases_normalize_to_same_backend(self):
        env = {ENV_KEYS[0]: "backend:native,max_split_size_mb:64", ENV_KEYS[1]: "backend:native"}
        result = allocator_environment("async", env)
        self.assertEqual(result, dict.fromkeys(ENV_KEYS, "backend:cudaMallocAsync,max_split_size_mb:64"))
        self.assertEqual(env[ENV_KEYS[1]], "backend:native")
        result = allocator_environment("expandable", {ENV_KEYS[1]: "max_split_size_mb:64"})
        self.assertEqual(result[ENV_KEYS[0]], result[ENV_KEYS[1]])
        self.assertIn("max_split_size_mb:64", result[ENV_KEYS[0]])

    def test_apply_before_torch_and_refuse_late_mutation(self):
        with patch.dict(os.environ, {ENV_KEYS[0]: "backend:native"}, clear=True):
            with patch.dict(sys.modules):
                sys.modules.pop("torch", None)
                apply_allocator_environment("async")
                self.assertEqual([os.environ[key] for key in ENV_KEYS], ["backend:cudaMallocAsync"]*2)
                sys.modules["torch"] = ModuleType("torch")
                # Idempotent calls after import do not change the environment.
                apply_allocator_environment("async")
                with self.assertRaisesRegex(RuntimeError, "before importing PyTorch"):
                    apply_allocator_environment("expandable")
                self.assertEqual([os.environ[key] for key in ENV_KEYS], ["backend:cudaMallocAsync"]*2)


class PresetTests(unittest.TestCase):
    def test_video_help_is_explicitly_cleared_on_image_preset(self):
        for architecture in ("wan", "ltx2"):
            video = batch_slider_args(frame_range(architecture, 16), 81)
            self.assertEqual(video["label"], "Frames")
            for image in ("krea", "anima", "xl", "moss"):
                geometry = frame_range(image, 16) if legacy_video_controls(image, SimpleNamespace()) else None
                update = batch_slider_args(geometry, 2)
                # Gradio's postprocessor discards None-valued update properties.
                state = dict(video)
                state.update({key: value for key, value in update.items() if value is not None})
                self.assertEqual(state, dict(minimum=1, maximum=8, step=1, label="Batch Size", info="", value=2))


class KitchenTests(unittest.TestCase):
    def test_current_pinned_release_requires_experimental_mode(self):
        self.assertTrue(kitchen_compat.compatible_release("0.2.45", True))
        self.assertFalse(kitchen_compat.compatible_release("0.2.45", False))
        self.assertTrue(kitchen_compat.compatible_release("0.2.40", False))
        self.assertFalse(kitchen_compat.compatible_release("0.2.46", True))

    def test_resident_admission_keeps_other_guards(self):
        args = SimpleNamespace(experimental_performance=True, disable_auto_performance=False, deterministic=False)
        module = ModuleType("backend.args")
        module.args = args
        with patch.dict(sys.modules, {"backend.args": module}):
            with patch.object(kitchen_compat, "installed_release", return_value="0.2.45"):
                self.assertTrue(kitchen_compat.resident_abi_enabled())
                args.disable_auto_performance = True
                self.assertFalse(kitchen_compat.resident_abi_enabled())
                args.disable_auto_performance = False
                args.deterministic = True
                self.assertFalse(kitchen_compat.resident_abi_enabled())
            args.deterministic = False
            with patch.object(kitchen_compat, "installed_release", return_value="0.2.40"):
                self.assertTrue(kitchen_compat.native_abi_enabled())
                self.assertFalse(kitchen_compat.resident_abi_enabled())


if __name__ == "__main__":
    unittest.main()
