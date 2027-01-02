"""Explicit, conservative offline GGUF route calibration.

Only exact shapes can *skip* llama.cpp in favor of the existing packed route.
Never changes allocation safety, fallback order, or OOM recovery.
"""
from functools import lru_cache
import json
import os


def gguf_key(qtype, batch_rows, output_width, input_width, dtype, baked):
    return f"{qtype}:{batch_rows}:{output_width}:{input_width}:{dtype}:{int(baked)}"


@lru_cache(maxsize=1)
def _rules():
    path = os.environ.get("FORGE_GGUF_CALIBRATION", "")
    if not path:
        return ()
    try:
        if os.path.getsize(path) > 65536:
            return ()
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if (type(payload) is not dict or type(payload.get("torch")) is not str
                or type(payload.get("device")) is not str or type(payload.get("skip_llamacpp")) is not list):
            return ()
        entries = payload["skip_llamacpp"]
        if len(entries) > 256 or not all(type(item) is str and len(item) <= 128 for item in entries):
            return ()
        return payload["torch"], payload["device"], frozenset(entries)
    except (OSError, ValueError, TypeError, UnicodeError):
        return ()


def calibration_active():
    return bool(_rules())


def should_skip_llamacpp(torch_version, capability, qtype, x, shape, baked):
    rules = _rules()
    if not rules or rules[0] != str(torch_version) or rules[1] != (
            f"sm{capability[0]}{capability[1]}"):
        return False
    if not x.is_cuda or x.numel() == 0 or len(shape) != 2:
        return False
    n, k = shape
    if x.shape[-1] != k:
        return False
    key = gguf_key(qtype, x.numel() // k, n, k,
                   str(x.dtype).removeprefix("torch."), baked)
    return key in rules[2]
