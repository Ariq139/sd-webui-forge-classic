import pytest
import torch

from backend.consuming_loader import consume_state_dict
from backend.embedding_rows import dense_embedding_rows
from backend.metadata_checkpoint import DeferredTensor, dense_component_streaming_supported, materialize_entry


class Source:
    def __init__(self, values):
        self.values = values
        self.reads = []

    def read(self, key, shape, dtype):
        self.reads.append(key)
        value = self.values[key]
        assert value.shape == shape and value.dtype == dtype
        return value.clone()


def descriptors(source):
    return {k: DeferredTensor(source, k, v.shape, v.dtype) for k, v in source.values.items()}


def test_dense_streaming_reads_by_leaf_and_skips_unrecognized_subtree():
    model = torch.nn.Sequential(torch.nn.Linear(8, 12), torch.nn.Linear(12, 4))
    values = {k: torch.randn_like(v) for k, v in model.state_dict().items()}
    values["unused.large.weight"] = torch.ones(4, 4)
    source = Source(values)
    state = descriptors(source)
    assert dense_component_streaming_supported(state)
    def normalize(name, value):
        if name.startswith("0."):
            assert all(not key.startswith("1.") for key in source.reads)
        return value
    missing, unexpected = consume_state_dict(model, state, materialize=materialize_entry, normalize=normalize)
    assert not missing
    assert unexpected == ["unused.large.weight"]
    assert not state
    assert source.reads == ["0.weight", "0.bias", "1.weight", "1.bias"]
    for k, v in model.state_dict().items():
        assert torch.equal(v, values[k])


def test_dense_admission_rejects_quantization_markers_and_packed_weights():
    source = Source({"layer.weight": torch.ones(32, 16)})
    state = descriptors(source)
    assert dense_component_streaming_supported(state)
    assert not dense_component_streaming_supported({**state, "layer.comfy_quant": torch.zeros(1, dtype=torch.uint8)})
    assert not dense_component_streaming_supported({**state, "other.weight": torch.zeros(4, 4, dtype=torch.int8)})


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_dense_rows_preserve_shape_dtype_and_duplicates(dtype, index_dtype):
    weight = torch.randn(128, 16).to(dtype)
    ids = torch.tensor([[3, 7, 3], [0, 2, 127]], dtype=index_dtype)
    selected = dense_embedding_rows(weight, ids)
    assert torch.equal(selected, torch.nn.functional.embedding(ids, weight))
    assert selected.dtype == dtype
    assert selected.shape == (2, 3, 16)


def test_dense_rows_reject_invalid_or_large_selection():
    weight = torch.ones(128, 16)
    assert dense_embedding_rows(weight, torch.tensor([-1])) is None
    assert dense_embedding_rows(weight, torch.tensor([128])) is None
    assert dense_embedding_rows(weight, torch.arange(32)) is None
    assert dense_embedding_rows(weight, torch.tensor([], dtype=torch.long)) is None
    assert dense_embedding_rows(weight.t(), torch.tensor([1])) is None
