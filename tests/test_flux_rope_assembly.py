import pytest
import torch

from backend.flux_rope_assembly import rope_geometry, rope_assembly_reference


def inputs(device, dtype, batch_freqs):
    def make(tokens):
        return tuple(torch.randn(2, tokens, 3, 4, 32, dtype=dtype, device=device)
                     .permute(2, 0, 3, 1, 4).unbind(0))
    text, image = make(13), make(31)
    theta = torch.randn(batch_freqs, 1, 44, 16, device=device)
    c, s = theta.cos(), theta.sin()
    pe = torch.stack((c, -s, s, c), dim=-1).unflatten(-1, (2, 2))
    scales = tuple(torch.rand(32, device=device, dtype=dtype) + 0.5 for _ in range(4))
    return text, image, pe, scales, (1e-5, 1e-6, 1e-4, 1e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch_freqs", [1, 2])
def test_reference_matches_independent_pair_rotation(dtype, batch_freqs):
    text, image, pe, scales, eps = inputs("cpu", dtype, batch_freqs)
    assert rope_geometry(text, image, pe, scales, eps) == (2, 4, 13, 31, 32, 3 * 2 * 4 * 44 * 32 * 2)
    result = rope_assembly_reference(text, image, pe, scales, eps)
    for plane in (0, 1):
        joined = torch.cat(tuple(torch.nn.functional.rms_norm(x, (32,), scales[i], eps[i])
                                 for i, x in ((plane, text[plane]), (plane + 2, image[plane]))), dim=2)
        even, odd = joined[..., 0::2].float(), joined[..., 1::2].float()
        expected = torch.stack((even * pe[..., 0, 0] + odd * pe[..., 0, 1],
                                even * pe[..., 1, 0] + odd * pe[..., 1, 1]), dim=-1).flatten(-2).to(dtype)
        torch.testing.assert_close(result[plane], expected, rtol=0.002, atol=0.002)
    torch.testing.assert_close(result[2], torch.cat((text[2], image[2]), dim=2), rtol=0, atol=0)
    assert rope_geometry(text, image, pe[:, :, :-1], scales, eps) is None
    assert rope_geometry(text, image, pe.to(dtype), scales, eps) is None
    assert rope_geometry(text, image, pe, (*scales[:3], torch.rand(64, dtype=dtype)[::2]), eps) is None
    assert rope_geometry(text, image, pe, scales, (0.0, *eps[1:])) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch_freqs", [1, 2])
def test_tiled_kernel_against_pinned_comfy_kitchen(dtype, batch_freqs):
    from importlib.metadata import version
    pytest.importorskip("triton")
    ck = pytest.importorskip("comfy_kitchen")
    if torch.cuda.get_device_capability() < (8, 0) or version("comfy-kitchen") != "0.2.40":
        pytest.skip("requires SM80+ and pinned Comfy-Kitchen")
    from backend.flux_rope_assembly_kernel import launch
    text, image, pe, scales, eps = inputs("cuda", dtype, batch_freqs)
    geometry = rope_geometry(text, image, pe, scales, eps)
    actual = launch(text, image, pe, scales, eps, geometry[:-1])
    assert actual is not None
    normalized = [torch.cat((torch.nn.functional.rms_norm(text[i], (32,), scales[i], eps[i]),
                             torch.nn.functional.rms_norm(image[i], (32,), scales[i+2], eps[i+2])), dim=2)
                  for i in (0, 1)]
    expected = (*ck.apply_rope(*normalized, pe), torch.cat((text[2], image[2]), dim=2))
    tolerance = 0.02 if dtype == torch.bfloat16 else 0.004
    for out, ref in zip(actual[:2], expected[:2]):
        assert out.is_contiguous()
        torch.testing.assert_close(out, ref, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)
