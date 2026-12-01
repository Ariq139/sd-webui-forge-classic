import sys
from types import SimpleNamespace

import pytest
import torch

from backend.gguf_stage_storage import gguf_stage_storage
from backend.multi_gpu import krea_stage_pipeline as pipeline


class ParameterGGUF(torch.nn.Parameter):
    def __new__(cls, data):
        return super().__new__(cls, data, requires_grad=False)

    def __init__(self, data):
        self.tensor_type = "Q4"
        self.gguf_cls = object()
        self.real_shape = torch.Size((8, 16))
        self.computation_dtype = torch.float16
        self.baked = False
        self.is_largest_weight = True

    def copy_with_data(self, data):
        new = ParameterGGUF(data)
        for name in ("tensor_type", "gguf_cls", "real_shape", "computation_dtype", "baked", "is_largest_weight"):
            setattr(new, name, getattr(self, name))
        return new


@pytest.fixture(autouse=True)
def fake_gguf(monkeypatch):
    monkeypatch.setitem(sys.modules, "backend.operations_gguf", SimpleNamespace(ParameterGGUF=ParameterGGUF))


def test_packed_copy_preserves_metadata_and_immutable_source():
    weight = ParameterGGUF(torch.arange(16, dtype=torch.uint8))
    stamp = gguf_stage_storage(weight)
    assert stamp.matches(weight)
    copy = stamp.rebuild((stamp.transfer_parts[0].clone(),))
    assert type(copy) is ParameterGGUF and copy.real_shape == weight.real_shape
    assert copy.gguf_cls is weight.gguf_cls and copy.is_largest_weight
    copy.data.zero_()
    copy.baked = True
    assert torch.equal(weight.data, torch.arange(16, dtype=torch.uint8))
    assert not weight.baked and stamp.matches(weight)
    weight.computation_dtype = torch.bfloat16
    assert not stamp.matches(weight)


def test_rebinding_storage_and_non_native_subclasses_decline():
    weight = ParameterGGUF(torch.zeros(16, dtype=torch.uint8))
    stamp = gguf_stage_storage(weight)
    weight.data = weight.data.clone()
    assert not stamp.matches(weight)
    class Derived(ParameterGGUF):
        pass
    assert gguf_stage_storage(Derived(torch.zeros(16, dtype=torch.uint8))) is None


def test_baked_and_unsupported_raw_layouts_decline():
    weight = ParameterGGUF(torch.zeros(16, dtype=torch.uint8))
    weight.baked = True
    assert gguf_stage_storage(weight) is None
    weight.baked = False
    weight.data = torch.zeros(32, dtype=torch.uint8)[::2]
    assert gguf_stage_storage(weight) is None
    assert gguf_stage_storage(ParameterGGUF(torch.zeros(16))) is None


def test_unquantized_gguf_requires_exact_logical_shape():
    weight = ParameterGGUF(torch.zeros(8, 16, dtype=torch.float16))
    weight.gguf_cls = None
    assert gguf_stage_storage(weight) is not None
    weight.real_shape = torch.Size((16, 8))
    assert gguf_stage_storage(weight) is None


def test_stage_uses_packed_source_for_gguf():
    block = torch.nn.Module()
    block.weight = ParameterGGUF(torch.zeros(16, dtype=torch.uint8))
    source, = pipeline.snapshot_sources(block)
    assert source.packed and source.matches(block.weight)
    assert type(source.rebuild((source.parts[0].clone(),))) is ParameterGGUF
