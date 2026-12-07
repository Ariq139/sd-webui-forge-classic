from dataclasses import dataclass

import torch

from backend.embedding_rows import row_indices, select_fields
from backend.text_processing.prefix_reuse import prefix_arithmetic_safe


@dataclass
class Params:
    orig_shape: tuple
    scale: torch.Tensor
    zeros: torch.Tensor = None
    is_weight: bool = True
    convrot: bool = False
    transposed: bool = False


def test_prefix_rejects_tensorwise_scale_and_non_dense_storage():
    model = torch.nn.Linear(8, 8).eval()
    assert prefix_arithmetic_safe(model)
    model.input_scale = torch.ones(())
    assert not prefix_arithmetic_safe(model)
    del model.input_scale
    model.weight = torch.nn.Parameter(model.weight.detach().to(torch.float8_e4m3fn), requires_grad=False)
    assert not prefix_arithmetic_safe(model)


def test_cpu_row_selection_int8():
    ids = torch.tensor([[6, 3, 6]])
    unique, inverse = row_indices(ids, 20)
    raw = torch.arange(160, dtype=torch.int8).reshape(20, 8)
    params = Params((20, 8), torch.arange(20, dtype=torch.float32))
    selected, metadata = select_fields("TensorWiseINT8Layout", raw, params, unique)
    torch.testing.assert_close(selected[inverse], raw[ids])
    torch.testing.assert_close(metadata.scale[inverse], params.scale[ids])
    assert metadata.orig_shape == (2, 8)
    params.scale = params.scale.reshape(20, 1)
    _, metadata = select_fields("TensorWiseINT8Layout", raw, params, unique)
    assert metadata.scale.shape == (2, 1)
    torch.testing.assert_close(metadata.scale[inverse], params.scale[ids])
    params.convrot = True
    assert select_fields("TensorWiseINT8Layout", raw, params, unique) is None


def test_cpu_row_selection_awq_column_metadata():
    raw = torch.arange(160, dtype=torch.int8).reshape(40, 4)
    params = Params((40, 8), torch.arange(80.).reshape(2, 40), torch.ones(2, 40))
    unique, inverse = row_indices(torch.tensor([8, 2, 8]), 40)
    selected, metadata = select_fields("TensorCoreAWQW4A16Layout", raw, params, unique)
    torch.testing.assert_close(selected[inverse], raw[torch.tensor([8, 2, 8])])
    torch.testing.assert_close(metadata.scale, params.scale[:, unique])
    assert metadata.orig_shape == (2, 8)
    assert row_indices(torch.tensor([-1]), 40) is None
    assert row_indices(torch.arange(10), 40) is None


def test_nvfp4_gather_matches_reference_unblock():
    from backend.embedding_rows import gather_nvfp4_block_scales
    rows, cols = 384, 12
    blocked = torch.arange(rows * cols, dtype=torch.int32).to(torch.uint8).reshape(rows, cols)
    def unblock(value, n):
        step = value.reshape(-1, 32, 4, 4).transpose(1, 2)
        step = step.reshape(n // 128, cols // 4, 128, 4).permute(0, 2, 1, 3)
        return step.reshape(n, cols)
    unique = torch.tensor([0, 31, 32, 127, 128, 255, 383])
    selected = gather_nvfp4_block_scales(blocked, unique, cols)
    torch.testing.assert_close(unblock(selected, 128)[:unique.numel()], unblock(blocked, rows)[unique])
