import pytest

from backend.pin_ranges import HostUnregisterError, reclaim_registered_keys


def test_reclaim_continues_after_failed_shared_registration():
    pinned = {"a", "b", "c"}
    owner = object()
    groups = {"a": (("a", "b"), owner), "b": (("a", "b"), owner)}
    called = []
    def release(key):
        called.append(key)
        if key in groups:
            raise HostUnregisterError("recoverable refusal")
        pinned.remove(key)

    failures = reclaim_registered_keys(pinned, release, groups)
    assert len(failures) == 1
    assert len(called) == 2
    assert pinned == {"a", "b"}
    assert groups["a"][1] is owner


def test_fatal_device_error_is_not_swallowed():
    def release(key):
        raise RuntimeError("device fault")
    with pytest.raises(RuntimeError, match="device fault"):
        reclaim_registered_keys({"a"}, release)
