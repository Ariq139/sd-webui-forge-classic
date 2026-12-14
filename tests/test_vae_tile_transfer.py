import pytest
import torch

from backend.vae_tile_transfer import float_tile, own_staged_tile, stage_decode_tiles, tile_decode_reserve, tile_reuses_input


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_float_tile_cpu_fallback(dtype):
    x = torch.arange(18, dtype=dtype).reshape(3, 6).transpose(0, 1)
    actual = float_tile(x, "cpu", enabled=True)
    assert actual.dtype == torch.float32 and actual.device.type == "cpu"
    torch.testing.assert_close(actual, x.float(), rtol=0, atol=0)


def test_staged_tiles_own_storage_even_if_already_contiguous():
    source = torch.ones((1, 2, 4, 4))
    view = source[:, :, :2, :]
    for tile in (source, view, source[:, :, :, :2]):
        owned = own_staged_tile(tile, True)
        assert owned.is_contiguous()
        owned.zero_()
        assert torch.all(source == 1)
        assert own_staged_tile(tile, False) is tile


def test_decode_reserve_checks_every_orientation_and_single_image():
    shape = (3, 16, 32, 128)
    tiles = ((64, 16), (16, 64), (32, 32))
    assert tile_reuses_input(shape, tiles)
    assert not tile_reuses_input(shape, ((32, 128),))
    assert tile_reuses_input(shape, ((32, 64),))
    calls = []

    def estimate(s, dtype):
        calls.append(s)
        return s[-1] * s[-2]

    assert tile_decode_reserve(shape, tiles, estimate, torch.float16) == 1024
    assert calls == [(1, 16, 32, 16), (1, 16, 16, 64), (1, 16, 32, 32)]


def test_staging_disabled_and_cpu_are_identity():
    x = torch.zeros((2, 16, 8, 8))
    args = (torch.device("cpu"), torch.float16, ((4, 4),), lambda *_: 0, "cpu")
    with torch.inference_mode():
        assert stage_decode_tiles(x, *args, enabled=True) is x
        args = (torch.device("cuda"), *args[1:])
        assert stage_decode_tiles(x, *args, enabled=False) is x


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_cuda_tile_promotion_preserves_fp32_values(dtype):
    x = torch.tensor([0., -0., 1., -1., 0.125, float("inf"), float("nan")], dtype=dtype, device="cuda")
    subnormal = torch.tensor([1, -32767], dtype=torch.int16, device="cuda").view(dtype)
    x = torch.cat((x, subnormal))
    actual = float_tile(x, "cpu", enabled=True)
    expected = x.float().cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(torch.signbit(actual[actual == 0]), torch.signbit(expected[expected == 0]))
    assert float_tile(x, "cuda", enabled=True).is_cuda


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@torch.inference_mode()
def test_staging_geometry_headroom_and_payload(monkeypatch):
    device = torch.device("cuda", torch.cuda.current_device())
    x = torch.randn((2, 16, 8, 8))
    args = (device, torch.float16, ((4, 4),), lambda *_: 0, "cpu")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (0, 0))
    assert stage_decode_tiles(x, *args, enabled=True) is x
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (1024**3, 1024**3))
    staged = stage_decode_tiles(x, *args, enabled=True)
    assert staged.device == device and staged.dtype == torch.float16
    torch.testing.assert_close(staged.cpu(), x.half(), rtol=0, atol=0)
    big = torch.zeros((2, 16, 512, 512))
    assert stage_decode_tiles(big, *args, enabled=True) is big
    video = x.unsqueeze(2).expand(-1, -1, 2, -1, -1).contiguous()
    assert stage_decode_tiles(video, *args, enabled=True) is video
