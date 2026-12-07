import numpy as np
import pytest
import torch
from backend.image_postprocessing import legacy_pixel_storage, chw_to_uint8


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_per_chunk_signed_storage_matches_whole_batch_conversion(dtype):
    pixels = torch.rand((5, 3, 13, 17), dtype=torch.float32)
    expected = pixels.clone().mul_(2.0).sub_(1.0).to(dtype)
    actual = torch.cat([legacy_pixel_storage(part.clone(), dtype) for part in pixels.split(2)])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_output_directed_pixels_preserve_float32_multiply_and_truncate(channels):
    pixels = np.linspace(0, 1, 10001, dtype=np.float32)
    pixels = np.broadcast_to(pixels.reshape(1, 1, -1), (channels, 1, pixels.size))
    reference = np.repeat(pixels, 3, axis=0) if channels == 1 else pixels
    reference = (255.0 * np.moveaxis(reference, 0, 2)).astype(np.uint8)
    assert np.array_equal(chw_to_uint8(pixels), reference)
