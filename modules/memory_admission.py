"""Conservative request-local admission for automatic batch/gallery safeguards.

Only audited inactive bundled callbacks may be ignored. Unknown extensions,
modified callback implementations and active built-ins retain their contracts.
"""
import inspect
import os


_BUILTINS = {
    "sd_forge_controlnet/scripts/controlnet.py": (
        "ControlNetForForgeOfficial",
        frozenset(("process_before_every_sampling", "postprocess_batch_list", "postprocess")), "units"),
    "sd_forge_compile/scripts/compile.py": (
        "TorchCompileForForge", frozenset(("process_batch",)), "automatic"),
    "sd_forge_radial/scripts/forge_radial.py": (
        "RadialAttentionForForge", frozenset(("process_before_every_sampling",)), "disabled"),
    "sd_forge_sparse/scripts/sparse.py": (
        "SparseAttentionForForge", frozenset(("process_before_every_sampling",)), "disabled"),
    "sd_forge_spectrum/scripts/spectrum.py": (
        "SpectrumForForge", frozenset(("process_before_every_sampling",)), "disabled"),
    "sd_forge_pid/scripts/pid.py": (
        "PiDForForge", frozenset(("post_sample", "postprocess")), "pid"),
}


def _source_is(callback, path):
    try:
        fn = inspect.unwrap(callback)
        return os.path.realpath(fn.__code__.co_filename) == path
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def _inactive(script, method, script_args, builtin_root):
    try:
        path = os.path.realpath(script.filename)
        relative = os.path.relpath(path, os.path.realpath(builtin_root)).replace(os.sep, "/")
        rule = _BUILTINS.get(relative)
        if rule is None or type(script).__name__ != rule[0] or method not in rule[1]:
            return False
        if method in vars(script) or not _source_is(getattr(script, method), path):
            return False
        start, end = script.args_from, script.args_to
        if type(start) is not int or type(end) is not int or not 0 <= start <= end:
            return False
        args = script_args[start:end]
        if len(args) != end - start:
            return False
        if rule[2] == "units":
            if "get_enabled_units" in vars(script) or not _source_is(script.get_enabled_units, path):
                return False
            return not script.get_enabled_units(args)
        if rule[2] == "automatic":
            return bool(args) and args[0] == "Automatic"
        if rule[2] == "pid":
            return bool(args) and args[0] is False and not script.results
        return bool(args) and args[0] is False
    except (AssertionError, AttributeError, KeyError, OSError, TypeError, ValueError):
        return False


def script_callbacks_safe(runner, script_args, methods, builtin_root):
    if runner is None:
        return True
    return all(_inactive(script, method, script_args, builtin_root)
               for method in methods for script in runner.ordered_scripts(method))


def sampling_callbacks_safe(callback_map, names, builtin_root):
    path = os.path.realpath(os.path.join(builtin_root, "sd_forge_lora_schedule/scripts/control.py"))
    for name in names:
        for item in callback_map.get(name, ()):
            callback = item.callback
            owner = getattr(callback, "__self__", None)
            # The bundled callback is a no-op outside scheduled requests.
            # Keep the source/owner guard; unknown callbacks stay conservative.
            predicate = getattr(callback, "_forge_parallel_batch_safe", None)
            if (name != "callbacks_cfg_denoiser" or getattr(owner, "__name__", None) != "LoRAControl"
                    or getattr(callback, "__name__", None) != "adjust_lora"
                    or not _source_is(callback, path) or not callable(predicate)):
                return False
            try:
                if not predicate():
                    return False
            except Exception:
                return False
    return True
