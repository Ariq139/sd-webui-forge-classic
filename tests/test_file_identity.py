import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from backend.file_identity import stable_sha256, get_or_hash, cached_sha256, file_identity
from backend.adapter_key_maps import ActivationKeyMaps


def test_exact_hash_and_alias_cache(tmp_path):
    path = tmp_path / "checkpoint.safetensors"
    data = b"checkpoint" * 600000
    path.write_bytes(data)
    records = {}
    expected = hashlib.sha256(data).hexdigest()
    assert get_or_hash(records, path) == expected
    assert cached_sha256(records, path) == expected
    assert get_or_hash(records, path, allow_hash=False) == expected


def test_distinct_files_and_replacement_with_older_mtime(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"one")
    b.write_bytes(b"two")
    records = {"checkpoint": {"mtime": 1e20, "sha256": "stale"}}
    assert get_or_hash(records, a) != get_or_hash(records, b)
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"new")
    old = a.stat()
    os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns - 1000000000))
    replacement.replace(a)
    assert cached_sha256(records, a) is None
    assert get_or_hash(records, a, allow_hash=False) is None
    assert get_or_hash(records, a) == hashlib.sha256(b"new").hexdigest()


def test_same_file_concurrent_misses_are_coalesced(tmp_path):
    path = tmp_path / "model"
    path.write_bytes(b"weights" * 10000)
    records = {}
    calls = []
    lock = Lock()
    def calculate(filename):
        with lock:
            calls.append(filename)
        return stable_sha256(filename)
    with ThreadPoolExecutor(max_workers=8) as pool:
        values = list(pool.map(lambda _: get_or_hash(records, path, calculate=calculate), range(16)))
    assert len(set(values)) == 1
    assert len(calls) == 1


def test_changed_file_during_cache_publication_is_rejected(tmp_path):
    import pytest
    path = tmp_path / "model"
    path.write_bytes(b"old")
    records = {}
    def calculate(filename):
        result = stable_sha256(filename)
        path.write_bytes(b"new revision")
        return result
    with pytest.raises(OSError, match="publication"):
        get_or_hash(records, path, calculate=calculate)
    assert records == {}


def test_adapter_map_is_reused_only_within_current_model_identity():
    calls = []
    def build(model):
        calls.append(model)
        return {"model": model}
    maps = ActivationKeyMaps()
    a, b = object(), object()
    first = maps.get("unet", a, build)
    assert maps.get("unet", a, build) is first
    assert maps.get("clip", a, build) is not first
    assert maps.get("unet", b, build)["model"] is b
    assert len(calls) == 3
    assert ActivationKeyMaps().get("unet", a, build) is not first


def test_activation_map_scope_is_reset_on_error():
    import pytest
    from backend.adapter_key_maps import activation_key_maps, current_key_maps
    outside = current_key_maps()
    with pytest.raises(ValueError):
        with activation_key_maps() as maps:
            assert current_key_maps() is maps
            with activation_key_maps() as nested:
                assert current_key_maps() is nested and nested is not maps
            assert current_key_maps() is maps
            raise ValueError("failed adapter")
    assert current_key_maps() is not maps
    assert current_key_maps() is not outside
