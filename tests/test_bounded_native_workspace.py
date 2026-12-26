"""Focused contracts for the pressure-only native workspace paths."""
import torch

from backend.bounded_native_mlp import MIB, run_chain, tile_plan
from backend.tiled_weight_merge import merge_tiles
from backend.tokenwise_workspace import run_chunks
from backend.vae_chunk_recovery import can_resume, finish_remaining


def test_whole_mlp_tiles_only_when_residency_and_savings_fit():
    geometry = (8192, 3072, 12288, 2)
    rows = tile_plan(*geometry, 64*MIB, 32*MIB, 680*MIB)
    assert rows == 1024
    assert not tile_plan(*geometry, 64*MIB, 32*MIB, 900*MIB)
    assert not tile_plan(*geometry, 256*MIB, 32*MIB, 680*MIB)
    assert not tile_plan(64, 3072, 12288, 2, 0, 0, 680*MIB)


def test_chain_handles_tail_and_preserves_activation_order():
    x = torch.arange(60, dtype=torch.float32).reshape(15, 4) / 60
    first = (lambda value: value * 2, lambda value: value - 1)
    last = lambda value: value[:, :2] + 3
    activation = lambda gate, up: torch.nn.functional.silu(gate) * up
    result = run_chain(x, 4, 2, first, last, activation)
    torch.testing.assert_close(result, last(activation(first[0](x), first[1](x))))


def test_independent_qkv_and_mlp_output_storages():
    x = torch.arange(30, dtype=torch.float32).reshape(2, 5, 3)
    operation = lambda value: torch.cat((value, value + 1, value + 2), dim=-1)
    qkv, mlp = run_chunks(x, 9, 2, operation, split_widths=(6, 3))
    torch.testing.assert_close(torch.cat((qkv, mlp), dim=-1), operation(x))
    assert qkv.untyped_storage().data_ptr() != mlp.untyped_storage().data_ptr()
    assert qkv.untyped_storage().nbytes() == qkv.numel() * qkv.element_size()
    assert mlp.untyped_storage().nbytes() == mlp.numel() * mlp.element_size()


def test_tiled_dense_merge_keeps_patch_order_and_original_immutable():
    weight = torch.arange(35, dtype=torch.float32).reshape(7, 5) / 32
    original = weight.clone()
    up = torch.arange(14, dtype=torch.float32).reshape(7, 2) / 32
    down = torch.arange(10, dtype=torch.float32).reshape(2, 5) / 32
    plans = [(up, down, 0.5), (up + 1, down, -0.25)]
    cast = lambda value, device, dtype, copy=False: value.to(device=device, dtype=dtype, copy=copy)
    result = merge_tiles(weight, plans, torch.device("cpu"), torch.float32, 3, cast)
    expected = weight.clone()
    for u, d, scale in plans:
        expected.add_((u @ d) * scale)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(weight, original)


def test_vae_recovery_preserves_completed_images_and_checks_geometry():
    source = torch.arange(30, dtype=torch.float32).reshape(5, 6)
    output = torch.full_like(source, -1)
    output[:2] = source[:2] * 2
    calls = []

    def run(chunk):
        calls.append(chunk.shape[0])
        return chunk * 2

    assert can_resume(output, 2, 5)
    assert not can_resume(output, 0, 5)
    assert not can_resume(output, 5, 5)
    assert finish_remaining(output, 2, source, run, 2) is output
    assert calls == [2, 1]
    torch.testing.assert_close(output, source * 2)
    assert finish_remaining(output, 2, source, lambda chunk: chunk[:, :1], 2) is None
