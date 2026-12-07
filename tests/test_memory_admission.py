from types import SimpleNamespace

from modules.memory_admission import script_callbacks_safe, sampling_callbacks_safe


def _script(tmp_path, relative, source):
    path = tmp_path / relative
    scope = {}
    exec(compile(source, str(path), "exec"), scope)
    script = scope["script"]
    script.filename = str(path)
    script.args_from, script.args_to = 0, 1
    return script


def test_disabled_bundled_controlnet_and_active_or_unknown_hooks(tmp_path):
    cn = _script(tmp_path, "sd_forge_controlnet/scripts/controlnet.py", """
class ControlNetForForgeOfficial:
    def get_enabled_units(self, units): return [u for u in units if u]
    def postprocess(self, *args): pass
    def process_before_every_sampling(self, *args): pass
script = ControlNetForForgeOfficial()
""")
    runner = SimpleNamespace(ordered_scripts=lambda method: [cn])
    methods = ("postprocess", "process_before_every_sampling")
    assert script_callbacks_safe(runner, [False], methods, tmp_path)
    assert not script_callbacks_safe(runner, [True], methods, tmp_path)
    assert not script_callbacks_safe(runner, [], methods, tmp_path)
    assert not script_callbacks_safe(runner, [False], ("unknown",), tmp_path)
    cn.postprocess = lambda *args: None
    assert not script_callbacks_safe(runner, [False], methods, tmp_path)


def test_inactive_builtin_compile_and_unknown_script(tmp_path):
    script = _script(tmp_path, "sd_forge_compile/scripts/compile.py", """
class TorchCompileForForge:
    def process_batch(self, *args): pass
script = TorchCompileForForge()
""")
    runner = SimpleNamespace(ordered_scripts=lambda method: [script])
    assert script_callbacks_safe(runner, ["Automatic"], ("process_batch",), tmp_path)
    assert not script_callbacks_safe(runner, ["dynamic"], ("process_batch",), tmp_path)
    script.filename = str(tmp_path / "external.py")
    assert not script_callbacks_safe(runner, ["Automatic"], ("process_batch",), tmp_path)


def test_inactive_builtin_lora_schedule(tmp_path):
    script = _script(tmp_path, "sd_forge_lora_schedule/scripts/control.py", """
class LoRAControl:
    mapping = {}
    @classmethod
    def adjust_lora(cls, params): pass
script = LoRAControl()
""")
    callback = SimpleNamespace(callback=script.adjust_lora)
    names = ("callbacks_cfg_denoiser", "callbacks_extra_noise")
    mapping = {names[0]: [callback]}
    assert sampling_callbacks_safe(mapping, names, tmp_path)
    script.mapping["active"] = [(1, 0), (2, 1)]
    assert not sampling_callbacks_safe(mapping, names, tmp_path)
    script.mapping.clear()
    mapping[names[1]] = [SimpleNamespace(callback=lambda: None)]
    assert not sampling_callbacks_safe(mapping, names, tmp_path)
