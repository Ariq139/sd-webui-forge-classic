import pytest
import torch
from unittest import mock

from backend.projection_packing import coalesce_rows_many, joined_rows_many


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("widths", [(256, 256, 256), (512, 256, 256, 512), (256, 256)])
@pytest.mark.parametrize("convrot", [False, True])
def test_offloaded_packed_attention_matches_original(widths, convrot):
    from backend.quantized_storage import _layout_types
    from backend.native_int8_rows import _cuda_backend
    if _layout_types() is None or _cuda_backend() is None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires SM80+ and pinned Comfy-Kitchen 0.2.40")
    from backend.operations_mixed_precision import mixed_precision_ops
    from backend.gate_up_packing import try_packed_projection_group
    from backend.args import args
    cls, params = _layout_types()
    layers = [mixed_precision_ops(compute_dtype=torch.bfloat16).Linear(256, n, bias=False).eval() for n in widths]
    raw = [torch.randint(-127, 128, (n, 256), dtype=torch.int8) for n in widths]
    views = coalesce_rows_many(*raw)
    for layer, view, n in zip(layers, views, widths):
        layer.weight = torch.nn.Parameter(cls(view, "TensorWiseINT8Layout",
            params(scale=torch.rand(n), orig_dtype=torch.bfloat16, orig_shape=(n, 256),
                   convrot=convrot, convrot_groupsize=256)), requires_grad=False)
        layer.layout_type = "TensorWiseINT8Layout"
        layer.quant_format = "int8_tensorwise"
    assert joined_rows_many(*(layer.weight._qdata for layer in layers)) is not None
    x = torch.randn(1, 256, 256, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad(), mock.patch.object(args, "pack_int8_qkv", True), mock.patch.object(args, "pin_quantized_weights", False):
        actual = try_packed_projection_group(x, *layers)
        if actual is None:
            pytest.skip("native packed route declined")
        for output, layer in zip(actual, layers):
            assert output.is_contiguous()
            torch.testing.assert_close(output, layer(x), rtol=0, atol=0)
        original = type(layers[0]).forward
        with mock.patch.object(type(layers[0]), "forward", lambda self, v: original(self, v) + 1):
            assert try_packed_projection_group(x, *layers) is None
