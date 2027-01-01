"""CPU tests of raw INT8 row dispatch, without importing the WebUI runtime."""
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch
import sys

import torch

from backend.quantization.layouts.embedding_rows import (
    decode_mixed_embedding_rows, int8_embedding_from_cast,
)


@dataclass
class Params:
    scale: torch.Tensor
    orig_dtype: torch.dtype
    orig_shape: tuple
    is_weight: bool = True
    convrot: bool = False
    convrot_groupsize: int = 256
    transposed: bool = False
    tiled: bool = False


class Wrapper:
    """A packed tensor advertises its logical floating dtype, not storage."""
    def __init__(self, raw, layout, params):
        self._qdata = raw
        self._layout_cls = layout
        self._params = params
        self.dtype = params.orig_dtype


class DispatchTests(TestCase):
    def setUp(self):
        self.raw = torch.arange(-64, 64, dtype=torch.int8).reshape(32, 4)
        self.ids = torch.tensor([[7, 1, 7], [3, 1, 0]])
        self.layout = "TensorWiseINT8Layout"
        self.params = Params(torch.arange(1, 33, dtype=torch.float32)/32,
                             torch.bfloat16, tuple(self.raw.shape))
        self.original = Wrapper(self.raw, self.layout, self.params)
        self.layer = SimpleNamespace(weight=self.original, padding_idx=None,
            max_norm=None, norm_type=2., scale_grad_by_freq=False, sparse=False)
        self.calls = []

        def decode(raw, params, ids):
            # Mirror the raw storage contract. A wrapper would report BF16.
            self.assertIs(type(raw), torch.Tensor)
            self.assertEqual(raw.dtype, torch.int8)
            self.calls.append((raw, params, ids))
            scale = params.scale.reshape(-1, 1)
            return torch.nn.functional.embedding(ids, raw.float()*scale).to(params.orig_dtype)

        ops = ModuleType("backend.quant_ops")
        ops.QuantizedTensor = Wrapper
        ops.get_layout_class = lambda name: SimpleNamespace(dequantize_embedding=decode)
        ops.awq_w4a16_embedding_lookup = ops.w4a8_embedding_lookup = ops.nvfp4_embedding_lookup = None
        context = patch.dict(sys.modules, {"backend.quant_ops": ops})
        context.start()
        self.addCleanup(context.stop)

    def expected(self):
        return torch.nn.functional.embedding(
            self.ids, self.raw.float()*self.params.scale.reshape(-1, 1)).bfloat16()

    def test_resident_cast_dispatches_raw_storage_and_cast_metadata(self):
        cast_params = Params(self.params.scale.clone(), torch.bfloat16, self.params.orig_shape,
                             convrot=True, convrot_groupsize=4, tiled=True)
        cast = Wrapper(self.raw.clone(), self.layout, cast_params)
        result = int8_embedding_from_cast(self.layer, cast, self.ids)
        self.assertIs(self.calls[0][0], cast._qdata)
        self.assertIs(self.calls[0][1], cast_params)
        # The mock verifies forwarding of ConvRot/tiled metadata, not the
        # actual GPU rotation or tiled kernel's arithmetic.
        torch.testing.assert_close(result, self.expected())

    def test_cpu_rows_preserve_duplicates_order_and_scales(self):
        result = decode_mixed_embedding_rows(self.original, self.ids, torch.device("cpu"))
        raw, params, _ = self.calls[0]
        self.assertEqual(raw.shape, (4, 4))
        self.assertEqual(params.orig_shape, (4, 4))
        torch.testing.assert_close(result, self.expected())

    def test_already_dense_cast_is_not_dequantized_twice(self):
        dense = (self.raw.float()*self.params.scale.reshape(-1, 1)).bfloat16()
        result = int8_embedding_from_cast(self.layer, dense, self.ids)
        self.assertFalse(self.calls)
        torch.testing.assert_close(result, self.expected())

    def test_integer_cast_without_metadata_is_rejected(self):
        with self.assertRaisesRegex(TypeError, "without quantization metadata"):
            int8_embedding_from_cast(self.layer, self.raw, self.ids)
        self.assertFalse(self.calls)


if __name__ == "__main__":
    main()
