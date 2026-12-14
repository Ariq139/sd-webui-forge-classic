"""Spatial-kernel oracle and placement accounting tests, without a checkpoint."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from backend.placement_scope import move_active_subtrees, placement_scope, requested_scope
from backend.wan_decode_transfer import decoder_scope, last_temporal_kernel, spatial_conv, single_frame_geometry


def size_of(module):
    return sum(t.numel() * t.element_size() for t in module.state_dict().values())


def test_decoder_placement_omits_encoder_and_pre_quant_conv():
    model = torch.nn.Module()
    for name in ("encoder", "conv1", "conv2", "decoder"):
        setattr(model, name, torch.nn.Conv3d(4, 4, 1))
    scope = decoder_scope(model, size_of)
    assert {name for name, _ in scope} == {"encoder", "conv1"}
    assert sum(size for _, size in scope) == size_of(model.encoder) + size_of(model.conv1)
    with placement_scope(model, scope):
        assert requested_scope(model) == scope
        move_active_subtrees(model, "meta", scope)
    assert model.encoder.weight.device.type == model.conv1.weight.device.type == "cpu"
    assert model.decoder.weight.device.type == model.conv2.weight.device.type == "meta"
    assert requested_scope(model) == ()


def test_decoder_placement_rejects_aliases():
    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(4, 4)
    model.conv1 = torch.nn.Linear(4, 4)
    model.decoder = model.encoder
    assert decoder_scope(model, size_of) == ()


@pytest.mark.parametrize("kt,groups,bias,stride,pad,dilation", [
    (1, 1, True, (1, 1), (1, 1), (1, 1)),
    (3, 1, True, (1, 1), (1, 1), (1, 1)),
    (3, 2, False, (2, 1), (1, 2), (1, 2)),
])
def test_single_frame_slice_matches_original_3d(kt, groups, bias, stride, pad, dilation):
    g = torch.Generator().manual_seed(2)
    x = torch.randn(2, 4, 1, 9, 11, generator=g)
    w = torch.randn(8, 4 // groups, kt, 3, 3, generator=g)
    b = torch.randn(8, generator=g) if bias else None
    kernel = last_temporal_kernel(w)
    assert kernel.is_contiguous()
    assert kernel.numel() * kt == w.numel()
    expected = F.conv3d(x, w[:, :, -1:], b, (1, *stride), (0, *pad), (1, *dilation), groups)
    actual = spatial_conv(x, kernel, b, stride, pad, dilation, groups)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_geometry_declines_multiframe_and_nonunit_temporal_stride():
    layer = SimpleNamespace(padding_mode="zeros", padding=(0, 1, 1),
                            stride=(1, 1, 1), dilation=(1, 1, 1),
                            kernel_size=(3, 3, 3), _padding=2)
    x = torch.empty(1, 4, 1, 8, 8)
    assert single_frame_geometry(layer, x)
    assert not single_frame_geometry(layer, x.expand(1, 4, 2, 8, 8))
    layer.stride = (2, 1, 1)
    assert not single_frame_geometry(layer, x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_cpu_slice_oracle(dtype):
    x = torch.randn(1, 8, 1, 16, 16, device="cuda", dtype=dtype)
    w = torch.randn(8, 8, 3, 3, 3, dtype=dtype)
    expected = F.conv3d(x, w.to("cuda")[:, :, -1:], padding=(0, 1, 1))
    actual = spatial_conv(x, last_temporal_kernel(w).to("cuda"), None,
                          (1, 1), (1, 1), (1, 1), 1)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.04)
