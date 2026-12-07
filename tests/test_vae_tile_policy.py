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


def test_video_estimate_uses_actual_spatial_and_temporal_tile():
    from backend.vae_tile_policy import video_tile_memory
    estimate = lambda shape, dtype: shape[0] * shape[2] * shape[3] * shape[4]
    kwargs = dict(output_scale=(lambda t: t * 4 - 3, 8, 8), output_channels=3)
    shape = (2, 16, 9, 64, 96)
    work = 4 * 16 * 32
    assert video_tile_memory(shape, 4, 16, 32, estimate, None, output_on_device=False, **kwargs) == work
    output_bytes = 33 * 512 * 768 * 3 * 4
    assert video_tile_memory(shape, 4, 16, 32, estimate, None, output_on_device=True, **kwargs) == work + 6 * output_bytes


def test_video_encoder_retains_temporal_scale_formula():
    from backend.vae_tile_policy import video_tile_memory
    estimate = lambda shape, dtype: shape[2] * shape[3] * shape[4]
    shape = (1, 3, 17, 128, 256)
    kwargs = dict(output_scale=(lambda t: (t + 3) // 4, 8, 8), output_channels=16, output_on_device=True, downscale=True)
    assert video_tile_memory(shape, 999, 64, 128, estimate, None, **kwargs) == 17 * 64 * 128 + 5 * 16 * 32 * 16 * 4 * 5


def test_allocation_retry_shrinks_without_swallowing_other_errors():
    import pytest
    from backend.vae_tile_policy import retry_tiles

    class OOM(Exception):
        pass

    calls, reclaimed = [], []
    def run(x, y, overlap):
        calls.append((x, y, overlap))
        if x > 16:
            raise OOM("allocation")
        return x, y, overlap

    assert retry_tiles(run, 64, 64, 16, lambda x, y: x*y, lambda: 1024,
                       lambda error: isinstance(error, OOM), lambda: reclaimed.append(True)) == (16, 16, 4)
    assert calls == [(64, 64, 16), (32, 32, 8), (16, 16, 4)]
    assert len(reclaimed) == 2
    with pytest.raises(ValueError):
        retry_tiles(lambda *args: (_ for _ in ()).throw(ValueError("device error")),
                    64, 64, 16, lambda x, y: x*y, lambda: 1024,
                    lambda error: isinstance(error, OOM), lambda: None)
    with pytest.raises(OOM):
        retry_tiles(run, 64, 64, 16, None, lambda: 1024,
                    lambda error: isinstance(error, OOM), lambda: None)


def test_retry_uses_actual_fitted_geometry_not_original_request():
    import pytest
    from backend.vae_tile_policy import retry_tiles

    class OOM(Exception):
        pass

    attempted = []
    def run(x, y, overlap):
        attempted.append((x, y, overlap))
        raise OOM("forced allocation failure")

    estimate = lambda x, y: x*y
    with pytest.raises(OOM):
        retry_tiles(run, 64, 64, 16, estimate, lambda: 256,
                    lambda error: isinstance(error, OOM), lambda: None,
                    prepare=lambda x, y, o: fit_tiles(x, y, o, estimate, 256))
    assert attempted == [(16, 16, 4)]

    attempted.clear()
    with pytest.raises(OOM):
        retry_tiles(run, 128, 128, 32, estimate, lambda: 1024,
                    lambda error: isinstance(error, OOM), lambda: None,
                    prepare=lambda x, y, o: fit_tiles(x, y, o, estimate, 1024))
    assert attempted == [(32, 32, 8), (16, 16, 4)]


def test_stripe_estimate_retains_output_and_reduces_large_blend_reserve():
    estimate = lambda shape, dtype: 0
    options = dict(output_scale=8, output_channels=3, output_on_device=True)
    shape = (2, 4, 512, 512)
    legacy = tile_memory(shape, 32, 32, estimate, None, **options)
    striped = tile_memory(shape, 32, 32, estimate, None, **options, stripes=True)
    output = 2 * 4096 * 4096 * 3 * 4
    assert output < striped < legacy
