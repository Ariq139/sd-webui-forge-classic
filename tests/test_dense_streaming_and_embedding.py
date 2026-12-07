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


def test_marked_quantized_component_reads_only_marker_before_leaf_loading():
    import json
    from backend.metadata_checkpoint import marked_component_streaming_supported
    values = {"layer.weight": torch.zeros(8, 16, dtype=torch.int8),
              "layer.weight_scale": torch.ones(8, 1),
              "layer.comfy_quant": torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode()), dtype=torch.uint8),
              "norm.weight": torch.ones(16)}
    source = Source(values)
    state = descriptors(source)
    assert marked_component_streaming_supported(state)
    assert source.reads == ["layer.comfy_quant"]
    assert type(state["layer.weight"]) is DeferredTensor
    assert type(state["layer.weight_scale"]) is DeferredTensor
    assert type(state["layer.comfy_quant"]) is torch.Tensor


def test_marked_streaming_rejects_implicit_or_conflicting_layouts():
    import json
    from backend.metadata_checkpoint import marked_component_streaming_supported
    values = {"layer.weight": torch.zeros(8, 16, dtype=torch.int8),
              "layer.weight_scale": torch.ones(8, 1),
              "layer.comfy_quant": torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode()), dtype=torch.uint8)}
    assert not marked_component_streaming_supported(descriptors(Source(values)), marker_budget=1)
    assert not marked_component_streaming_supported(descriptors(Source({k: v for k, v in values.items() if not k.endswith("comfy_quant")})))
    assert not marked_component_streaming_supported(descriptors(Source({**values, "other.weight": torch.zeros(8,16,dtype=torch.int8)})))
    assert not marked_component_streaming_supported(descriptors(Source({**values, "layer.weight_scale_2": torch.ones(1)})))
    assert not marked_component_streaming_supported(descriptors(Source({**values, "layer.weight": torch.ones(8,16)})))


def test_marked_streaming_preserves_custom_leaf_companion_values():
    import json
    from backend.metadata_checkpoint import marked_component_streaming_supported

    class Leaf(torch.nn.Module):
        def _load_from_state_dict(self, state, prefix, *args):
            self.loaded = tuple(state.pop(prefix + key) for key in ("weight", "weight_scale", "comfy_quant"))

    model = torch.nn.Sequential(Leaf(), Leaf())
    values = {}
    for index in (0, 1):
        values.update({f"{index}.weight": torch.full((8,16), index, dtype=torch.int8),
                       f"{index}.weight_scale": torch.ones(8,1),
                       f"{index}.comfy_quant": torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode()), dtype=torch.uint8)})
    source = Source(values)
    state = descriptors(source)
    assert marked_component_streaming_supported(state)
    missing, unexpected = consume_state_dict(model, state, materialize=materialize_entry)
    assert not missing and not unexpected and not state
    assert source.reads == ["0.comfy_quant", "1.comfy_quant", "0.weight", "0.weight_scale", "1.weight", "1.weight_scale"]
    for index, leaf in enumerate(model):
        for key, loaded in zip(("weight", "weight_scale", "comfy_quant"), leaf.loaded):
            torch.testing.assert_close(loaded, values[f"{index}.{key}"], rtol=0, atol=0)
