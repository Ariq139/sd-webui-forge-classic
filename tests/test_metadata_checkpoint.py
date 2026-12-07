import os

import pytest
import torch
from safetensors.torch import save_file
from backend.metadata_checkpoint import (
    DeferredTensor, MetadataCheckpoint, MetadataPlanUnsupported, materialize_component,
)


def test_only_requested_component_is_read_after_header_planning(tmp_path):
    path = tmp_path / "model.safetensors"
    tensors = {"a.weight": torch.arange(24, dtype=torch.int8).reshape(6, 4),
               "b.weight": torch.randn(12, 7, dtype=torch.bfloat16), "norm": torch.ones(2)}
    save_file(tensors, path, metadata={"format": "test"})
    with MetadataCheckpoint(small_bytes=8) as plan:
        state, metadata = plan.load_file(path, return_metadata=True)
        assert metadata == {"format": "test"}
        assert type(state["a.weight"]) is DeferredTensor
        assert type(state["b.weight"]) is DeferredTensor
        assert torch.equal(state["norm"], tensors["norm"])
        a = {"weight": state.pop("a.weight")}
        materialize_component(a)
        assert torch.equal(a["weight"], tensors["a.weight"])
        assert type(state["b.weight"]) is DeferredTensor
        materialize_component(state)
        assert torch.equal(state["b.weight"], tensors["b.weight"])


def test_descriptor_never_fabricates_tensor_data(tmp_path):
    path = tmp_path / "model.safetensors"
    save_file({"weight": torch.ones(8, 8)}, path)
    with MetadataCheckpoint(small_bytes=0) as plan:
        weight = plan.load_file(path)["weight"]
        assert weight.size(0) == 8 and weight.numel() == 64
        with pytest.raises(TypeError):
            torch.std(weight)
        with pytest.raises(MetadataPlanUnsupported):
            bool(weight)


def test_file_change_is_not_silently_read(tmp_path):
    path = tmp_path / "model.safetensors"
    save_file({"weight": torch.ones(8, 8)}, path)
    with MetadataCheckpoint(small_bytes=0) as plan:
        weight = plan.load_file(path)["weight"]
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000000))
        with pytest.raises(RuntimeError, match="changed during load"):
            weight.materialize()


def test_explicit_pread_does_not_fallback_to_mapping(tmp_path):
    path = tmp_path / "model.safetensors"
    save_file({"weight": torch.ones(8, 8)}, path)
    calls = []
    def old_opener(path, **kwargs):
        calls.append(kwargs)
        if "backend" in kwargs:
            raise TypeError("backend unavailable")
        raise AssertionError("must not map")
    with MetadataCheckpoint(disable_mmap=True, opener=old_opener) as plan:
        with pytest.raises(MetadataPlanUnsupported):
            plan.load_file(path)
    assert calls == [{"framework": "pt", "device": "cpu", "backend": "pread"}]
