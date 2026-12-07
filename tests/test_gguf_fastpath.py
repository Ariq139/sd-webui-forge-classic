import unittest
from contextlib import nullcontext
from unittest import mock

import torch
from gguf import GGMLQuantizationType

from backend import operations, operations_gguf
from backend.operations_gguf import ParameterGGUF


class FakeCudaTensor:
    device = torch.device("cuda:0")
    dtype = torch.float16
    shape = (1, 4)

    def stride(self):
        return (4, 1)


def make_gguf_weight(*, dtype=torch.uint8, baked=False):
    weight = ParameterGGUF(
        torch.arange(8, dtype=dtype),
        tensor_type=GGMLQuantizationType.Q4_0,
        tensor_shape=(2, 4),
    )
    weight.baked = baked
    return weight


class GGUFLinearFastPathTests(unittest.TestCase):
    def setUp(self):
        operations_gguf._CUDA_LINEAR_QTYPE_SUPPORT.clear()
        operations_gguf._CUDA_LINEAR_FAILURES.clear()

    def test_kernel_only_accepts_original_contiguous_packed_bytes(self):
        supported_module = mock.Mock()
        supported_module.may_support_linear_qtype_name.return_value = True
        fake_input = FakeCudaTensor()

        with mock.patch.object(operations_gguf, "_llamacpp_cuda_module", return_value=supported_module):
            self.assertTrue(operations_gguf.can_use_llamacpp_cuda_linear(make_gguf_weight(), fake_input))
            self.assertFalse(operations_gguf.can_use_llamacpp_cuda_linear(make_gguf_weight(baked=True), fake_input))
            self.assertFalse(operations_gguf.can_use_llamacpp_cuda_linear(make_gguf_weight(dtype=torch.float16), fake_input))

        supported_module.may_support_linear_qtype_name.assert_called_once_with("Q4_0")

    def test_known_unsupported_shape_is_not_retried(self):
        module = mock.Mock()
        module.may_support_linear_qtype_name.return_value = True
        module.linear.side_effect = RuntimeError("unsupported input shape")
        weight = make_gguf_weight()
        fake_input = FakeCudaTensor()

        with mock.patch.object(operations_gguf, "_llamacpp_cuda_module", return_value=module):
            self.assertIsNone(operations_gguf.try_llamacpp_cuda_linear(weight, fake_input, None))
            self.assertIsNone(operations_gguf.try_llamacpp_cuda_linear(weight, fake_input, None))

        module.linear.assert_called_once()

    def test_out_of_memory_from_kernel_is_propagated(self):
        module = mock.Mock()
        module.may_support_linear_qtype_name.return_value = True
        module.linear.side_effect = RuntimeError("out of memory")
        with (
            mock.patch.object(operations_gguf, "_llamacpp_cuda_module", return_value=module),
            mock.patch.object(operations_gguf.memory_management, "is_oom", return_value=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                operations_gguf.try_llamacpp_cuda_linear(make_gguf_weight(), FakeCudaTensor(), None)

    def test_qtype_support_is_checked_and_cached_before_weight_preparation(self):
        module = mock.Mock()
        module.may_support_linear_qtype_name.return_value = False
        with mock.patch.object(operations_gguf, "_llamacpp_cuda_module", return_value=module):
            self.assertFalse(operations_gguf.can_use_llamacpp_cuda_linear(make_gguf_weight(), FakeCudaTensor()))
            self.assertFalse(operations_gguf.can_use_llamacpp_cuda_linear(make_gguf_weight(), FakeCudaTensor()))
        module.may_support_linear_qtype_name.assert_called_once_with("Q4_0")

    def test_packed_weight_cast_preserves_bytes_and_uses_temporary_storage(self):
        layer = operations.ForgeOperationsGGUF.Linear()
        layer.weight = make_gguf_weight()
        layer.bias = None
        layer.weight_function = []
        layer.bias_function = []
        inputs = torch.ones((1, 4), dtype=torch.float16)

        copied, _, _ = operations.weights_manual_cast(
            layer, inputs, weight_fn=lambda value: value, skip_weight_dtype=True, skip_bias_dtype=True
        )

        self.assertEqual(copied.dtype, torch.uint8)
        self.assertIsNot(copied, layer.weight)
        self.assertNotEqual(copied.data.data_ptr(), layer.weight.data.data_ptr())
        torch.testing.assert_close(copied.data, layer.weight.data)

    def test_fast_path_fallback_reuses_packed_copy_without_second_cast(self):
        layer = operations.ForgeOperationsGGUF.Linear()
        layer.weight = make_gguf_weight()
        layer.bias = None
        layer.weight_function = []
        layer.bias_function = []
        inputs = torch.tensor([[1.0, 2.0, -1.0, 0.5]])
        prepared = make_gguf_weight()
        dense_weight = torch.tensor([[0.25, 0.5, -0.5, 0.75], [1.0, 0.0, 0.25, -1.0]])

        with (
            mock.patch.object(operations, "can_use_llamacpp_cuda_linear", return_value=True),
            mock.patch.object(operations, "weights_manual_cast", return_value=(prepared, None, None)) as cast,
            mock.patch.object(operations, "try_llamacpp_cuda_linear", return_value=None),
            mock.patch.object(operations, "dequantize_tensor", return_value=dense_weight) as dequantize,
            mock.patch.object(operations.args, "enable_triton_backend", False, create=True),
        ):
            output = layer(inputs)

        cast.assert_called_once()
        self.assertTrue(cast.call_args.kwargs["skip_weight_dtype"])
        dequantize.assert_called_once_with(prepared)
        torch.testing.assert_close(output, torch.nn.functional.linear(inputs, dense_weight))


class ProfilerRegionTests(unittest.TestCase):
    def tearDown(self):
        from backend.performance import set_profiler_enabled

        set_profiler_enabled(False)

    def test_region_is_noop_when_profiling_is_disabled(self):
        with mock.patch("torch.profiler.record_function") as record:
            with operations_gguf.record_region("forge::test"):
                pass
        record.assert_not_called()

    def test_region_is_recorded_when_profiling_is_enabled(self):
        from backend.performance import set_profiler_enabled

        set_profiler_enabled(True)
        with mock.patch("torch.profiler.record_function", return_value=nullcontext()) as record:
            with operations_gguf.record_region("forge::test"):
                pass
        record.assert_called_once_with("forge::test")


if __name__ == "__main__":
    unittest.main()


def test_block_row_gather_matches_dense_q4_and_q8():
    from backend.operations_gguf import _packed_k_rows, _row_subset, dequantize_tensor

    for qtype in (GGMLQuantizationType.Q4_0, GGMLQuantizationType.Q8_0, GGMLQuantizationType.Q4_K):
        quant = operations_gguf.QUANTS_MAPPING[qtype]
        k = quant.block_size
        raw = torch.zeros((8, quant.type_size), dtype=torch.uint8)
        # Finite scales and different block data for independent logical rows.
        raw[:, :2] = torch.tensor([0, 60], dtype=torch.uint8)
        raw[:, -1] = torch.arange(8, dtype=torch.uint8)
        weight = ParameterGGUF(raw, tensor_type=qtype, tensor_shape=(8, k))
        weight.computation_dtype = torch.float16
        ids = torch.tensor([5, 1, 5, 7])
        for baked in (False, True):
            if baked:
                quant.bake(weight)
            rows = _packed_k_rows(weight)
            assert rows is not None
            subset = _row_subset(weight, rows.index_select(0, ids))
            expected = dequantize_tensor(weight.copy_with_data(weight.data.clone())).index_select(0, ids)
            torch.testing.assert_close(dequantize_tensor(subset), expected, rtol=0, atol=0)


def test_q8_signed_payload_matches_independent_reference():
    from backend.operations_gguf import _packed_k_rows, _row_subset, dequantize_tensor

    codes = torch.tensor([-128, -127, -17, -1, 0, 1, 31, 127], dtype=torch.int8).repeat(4)
    for dtype in (torch.float16, torch.bfloat16):
        raw = torch.cat((torch.tensor([0.5], dtype=torch.float16).view(torch.uint8),
                         codes.view(torch.uint8))).repeat(3, 1)
        weight = ParameterGGUF(raw.clone(), tensor_type=GGMLQuantizationType.Q8_0, tensor_shape=(3, 32))
        weight.computation_dtype = dtype
        reference = (codes.to(dtype) * 0.5).repeat(3, 1)
        for baked in (False, True):
            if baked:
                weight.gguf_cls.bake(weight)
            rows = _packed_k_rows(weight)
            selected = _row_subset(weight, rows.index_select(0, torch.tensor([2, 0])))
            torch.testing.assert_close(dequantize_tensor(selected), reference[[2, 0]], rtol=0, atol=0)
            torch.testing.assert_close(dequantize_tensor(weight.copy_with_data(weight.data.clone())),
                                       reference, rtol=0, atol=0)


def test_chunk_retry_reduces_actual_rows_after_allocation_failure():
    from backend import operations_gguf as gg
    weight = mock.Mock()
    weight.shape = (4096, 4096)
    rows = mock.Mock(shape=(4096, 2176))
    x = torch.ones((2, 4096), dtype=torch.float16)
    with (mock.patch.object(gg, "chunked_gguf_linear_candidate", return_value=True),
          mock.patch.object(gg, "_packed_k_rows", return_value=rows),
          mock.patch.object(gg.memory_management, "get_free_memory", return_value=2**30),
          mock.patch.object(gg.memory_management, "soft_empty_cache") as cleanup,
          mock.patch.object(gg, "_chunked_linear_once",
                            side_effect=[torch.OutOfMemoryError("forced"), "ok"]) as run):
        assert gg.try_chunked_gguf_linear(weight, x) == "ok"
        assert run.call_args_list[1].args[-1] < run.call_args_list[0].args[-1]
        cleanup.assert_called_once_with(force=True)


def test_prepared_transfer_oom_retries_original_weight_without_second_full_cast():
    layer = operations.ForgeOperationsGGUF.Linear().eval()
    layer.weight = make_gguf_weight()
    layer.bias = None
    layer.weight_function = []
    layer.bias_function = []
    x = torch.ones((1, 4), dtype=torch.float16)
    output = torch.ones((1, 2), dtype=torch.float16)
    cast = mock.Mock(side_effect=torch.OutOfMemoryError("forced transfer failure"))
    with (mock.patch.object(operations, "weights_manual_cast", cast),
          mock.patch.object(operations, "_NATIVE_WEIGHTS_MANUAL_CAST", cast),
          mock.patch.object(operations, "chunked_gguf_linear_eligible", return_value=True),
          mock.patch.object(operations, "packed_transfer_pressure", return_value=False),
          mock.patch.object(operations, "can_use_llamacpp_cuda_linear", return_value=True),
          mock.patch.object(operations.memory_management, "soft_empty_cache") as cleanup,
          mock.patch.object(operations, "try_chunked_gguf_linear", return_value=output) as bounded):
        result = layer(x)
    assert result is output
    cast.assert_called_once()
    bounded.assert_called_once_with(layer.weight, x, None, after_oom=True)
    cleanup.assert_called_once_with(force=True)


def test_gguf_oom_classification_does_not_swallow_device_errors():
    from backend.operations_gguf import gguf_allocation_oom
    assert gguf_allocation_oom(torch.OutOfMemoryError("forced"))
    assert gguf_allocation_oom(RuntimeError("CUDA error: out of memory"))
    assert not gguf_allocation_oom(RuntimeError("CUDA error: illegal memory access"))
    assert not gguf_allocation_oom(RuntimeError("invalid shape"))
