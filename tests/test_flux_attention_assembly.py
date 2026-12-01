import pytest
import torch

from backend.flux_attention_assembly import assembly_geometry


def inputs(device, dtype):
    # Match FLUX QKV views after projection (token-major, strided head-major views).
    def make(tokens):
        qkv = torch.randn(2, tokens, 3, 4, 32, dtype=dtype, device=device)
        return tuple(qkv.permute(2, 0, 3, 1, 4).unbind(0))
    return make(13), make(31)


def test_geometry_accepts_realistic_strided_views_and_rejects_mismatch(monkeypatch):
    text, image = inputs("cpu", torch.bfloat16)
    assert assembly_geometry(text, image) == (2, 4, 13, 31, 32, 3 * 2 * 4 * 44 * 32 * 2)
    assert not text[0].is_contiguous()
    assert assembly_geometry(text, image[:2]) is None
    assert assembly_geometry(text, (image[0], image[1], image[2].float())) is None
    assert assembly_geometry(text, (image[0], image[1], image[2][:, :, :-1])) is None
    assert assembly_geometry(text, tuple(t[:, :2] for t in image)) is None
    from backend import flux_attention_assembly as assembly
    monkeypatch.setattr(assembly, "MAX_ASSEMBLY_BYTES", 1)
    assert assembly_geometry(text, image) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_single_launch_assembly_matches_cat(dtype):
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires SM80+")
    from backend.flux_attention_assembly_kernel import launch
    text, image = inputs("cuda", dtype)
    geometry = assembly_geometry(text, image)
    actual = launch(text, image, geometry[:-1])
    assert actual is not None
    for result, a, b in zip(actual, text, image):
        assert result.is_contiguous()
        torch.testing.assert_close(result, torch.cat((a, b), dim=2), rtol=0, atol=0)
    actual[0].zero_()
    torch.testing.assert_close(actual[1], torch.cat((text[1], image[1]), dim=2), rtol=0, atol=0)
