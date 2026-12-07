from dataclasses import dataclass
import torch

from backend.embedding_rows import embedding_row_policy, select_fields, gather_nvfp4_block_scales


def test_automatic_int4_admission_does_not_require_legacy_switches():
    for layout in ("TensorWiseINT8Layout", "TensorCoreAWQW4A16Layout",
                   "AsymW4A8Int8Layout", "TensorCoreNVFP4Layout"):
        assert embedding_row_policy(layout, True, False, False)
        assert not embedding_row_policy(layout, False, False, False)
    assert not embedding_row_policy("UnknownLayout", True, True, True)
    assert embedding_row_policy("TensorCoreAWQW4A16Layout", False, True, True)
    assert not embedding_row_policy("TensorCoreAWQW4A16Layout", False, True, False)


@dataclass(frozen=True)
class AWQ:
    orig_shape: tuple
    scale: torch.Tensor
    zeros: torch.Tensor
    transposed: bool = False


def test_awq_selects_raw_rows_and_corresponding_group_columns():
    raw = torch.arange(48, dtype=torch.int8).reshape(8, 6)
    scale = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    params = AWQ((8, 12), scale, scale + 100)
    ids = torch.tensor([7, 2, 0])
    selected, out = select_fields("TensorCoreAWQW4A16Layout", raw, params, ids)
    assert torch.equal(selected, raw[ids])
    assert torch.equal(out.scale, scale[:, ids])
    assert torch.equal(out.zeros, (scale + 100)[:, ids])
    assert out.orig_shape == (3, 12)


@dataclass(frozen=True)
class W4A8:
    orig_shape: tuple
    scale: torch.Tensor
    s_channel: torch.Tensor
    correction: torch.Tensor
    mma_packed: bool = False


def test_w4a8_selects_all_row_metadata_without_requantization():
    raw = torch.arange(48, dtype=torch.int8).reshape(8, 6)
    scale = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    channel = torch.arange(8, dtype=torch.float32).reshape(8, 1)
    correction = scale.T + 100
    ids = torch.tensor([7, 1, 3])
    selected, out = select_fields("AsymW4A8Int8Layout", raw, W4A8((8, 12), scale, channel, correction), ids)
    assert torch.equal(selected, raw[ids])
    assert torch.equal(out.scale, scale[ids])
    assert torch.equal(out.s_channel, channel[ids])
    assert torch.equal(out.correction, correction[:, ids])
    assert out.orig_shape == (3, 12)


def _reference_blocked(logical):
    rows, cols = logical.shape
    result = torch.empty_like(logical).flatten()
    for r in range(rows):
        for c in range(cols):
            tile = (r // 128) * (cols // 4) + c // 4
            offset = tile * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4
            result[offset] = logical[r, c]
    return result.reshape(rows, cols)


def test_nvfp4_scale_gather_preserves_selected_bytes_across_blocks():
    logical = torch.arange(256 * 8, dtype=torch.int64).reshape(256, 8).remainder(251).to(torch.uint8)
    blocked = _reference_blocked(logical)
    ids = torch.tensor([0, 31, 32, 127, 128, 255])
    output = gather_nvfp4_block_scales(blocked, ids, 8)
    expected = torch.zeros((128, 8), dtype=torch.uint8)
    expected[:len(ids)] = logical[ids]
    assert torch.equal(output, _reference_blocked(expected))
