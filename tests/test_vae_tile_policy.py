from backend.vae_tile_policy import fit_tiles, tile_memory


def test_tiled_estimate_uses_maximum_clipped_orientation():
    estimate = lambda shape, dtype: shape[0] * shape[2] * shape[3]
    assert tile_memory((3, 4, 512, 512), 64, 64, estimate, None,
                       output_scale=8, output_channels=3, output_on_device=False) == 4096
    assert tile_memory((3, 4, 16, 512), 64, 64, estimate, None,
                       output_scale=8, output_channels=3, output_on_device=False) == 2048


def test_output_buffers_are_reserved_only_on_vae_device():
    estimate = lambda shape, dtype: 100
    args = dict(output_scale=2, output_channels=3)
    assert tile_memory((2, 4, 8, 8), 64, 64, estimate, None, output_on_device=True, **args) == 100 + 16 * 16 * 3 * 4 * 10
    assert tile_memory((2, 4, 8, 8), 64, 64, estimate, None, output_on_device=False, **args) == 100


def test_oom_retry_preserves_valid_overlap_and_alignment():
    estimate = lambda x, y: x * y
    assert fit_tiles(64, 64, 16, estimate, 4096) == (64, 64, 16)
    assert fit_tiles(64, 64, 16, estimate, 1000) == (16, 16, 4)
    assert fit_tiles(512, 512, 64, estimate, 20000, alignment=16, minimum=64) == (128, 128, 16)
    assert fit_tiles(64, 64, 16, estimate, 0) == (16, 16, 4)
