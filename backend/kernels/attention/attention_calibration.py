"""Optional, exact-shape attention choices from an offline CUDA-event benchmark.

No GPU synchronization or filesystem access occurs in the denoising loop.
Rules cannot admit an attention workload rejected by the normal safe cap.
"""
from functools import lru_cache
import json
import os


def shape_key(batch, heads, queries, keys, width, dtype, skip_reshape):
    return f"{batch}:{heads}:{queries}:{keys}:{width}:{dtype}:{int(skip_reshape)}"


@lru_cache(maxsize=1)
def _rules():
    path = os.environ.get("FORGE_ATTENTION_CALIBRATION", "")
    if not path:
        return ()
    try:
        if os.path.getsize(path) > 65536:
            return ()
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if (type(payload) is not dict or type(payload.get("torch")) is not str
                or type(payload.get("device")) is not str or type(payload.get("rules")) is not dict):
            return ()
        if len(payload["rules"]) > 256 or not all(
                type(key) is str and len(key) <= 96 and type(value) is bool
                for key, value in payload["rules"].items()):
            return ()
        return payload["torch"], payload["device"], payload["rules"]
    except (OSError, ValueError, TypeError, UnicodeError):
        return ()


def calibrated_sdpa(torch_version, compute_capability, batch, heads, queries, keys,
                    width, dtype, skip_reshape, *, baseline_safe):
    """None means uncalibrated; a rule may only disable an existing safe route."""
    if not baseline_safe:
        return None
    rules = _rules()
    if not rules or rules[0] != str(torch_version) or rules[1] != (
            f"sm{compute_capability[0]}{compute_capability[1]}"):
        return None
    key = shape_key(batch, heads, queries, keys, width, dtype, skip_reshape)
    return rules[2].get(key)
