"""Configure CUDA allocator settings before PyTorch loads its native library."""
import os
import sys


ENV_KEYS = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")


def _entries(config):
    # Lists such as roundup_power2_divisions:[256:1,512:2,>:8]
    # contain commas that are not top-level option separators.
    start = depth = 0
    for index, char in enumerate(config):
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth < 0:
                raise ValueError("Unbalanced brackets in PyTorch allocator settings")
        elif char == "," and depth == 0:
            yield config[start:index].strip()
            start = index + 1
    if depth:
        raise ValueError("Unbalanced brackets in PyTorch allocator settings")
    yield config[start:].strip()


def override_config(config, mode):
    if mode not in ("native", "async", "expandable"):
        raise ValueError("Unknown CUDA allocator mode")
    entries = [entry for entry in _entries(config) if entry and
               entry.partition(":")[0].strip() not in ("backend", "expandable_segments")]
    entries.insert(0, "backend:cudaMallocAsync" if mode == "async" else "backend:native")
    if mode != "async":
        entries.append("expandable_segments:" + ("True" if mode == "expandable" else "False"))
    return ",".join(entries)


def allocator_environment(mode, environ):
    # Match the CUDA load-time lookup order. Preserve the effective inherited
    # options, not conflicting options from an inactive alias.
    existing = next((environ[key] for key in ENV_KEYS if key in environ), "")
    value = override_config(existing, mode)
    return dict.fromkeys(ENV_KEYS, value)


def apply_allocator_environment(mode):
    updates = allocator_environment(mode, os.environ)
    if all(os.environ.get(key) == value for key, value in updates.items()):
        return
    if "torch" in sys.modules:
        raise RuntimeError("CUDA allocator must be selected before importing PyTorch. "
                           "Restart the launcher with matching PYTORCH_ALLOC_CONF and "
                           "PYTORCH_CUDA_ALLOC_CONF, or remove the allocator override.")
    # Static allocator selection and later config parsing must see the same
    # backend, including on versions with different alias precedence.
    os.environ.update(updates)
