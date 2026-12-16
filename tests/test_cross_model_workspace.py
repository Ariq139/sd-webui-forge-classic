import pytest
import torch

from backend.tokenwise_workspace import chunk_rows, run_chunks
from backend.vae_fused_strips import strip_ranges, native_norm_conv


def test_chunk_policy_and_token_order():
    assert chunk_rows(1, 16, 64, 2) == 0
    rows = chunk_rows(2, 4096, 6144, 2)
    assert 32 <= rows < 4096
    x = torch.arange(2 * 71 * 3).reshape(2, 71, 3).float()
    torch.testing.assert_close(run_chunks(x, 3, 32, lambda t: t + 1), x + 1, rtol=0, atol=0)


def test_strip_halos_cover_full_frame_without_duplication():
    for height in (1, 7, 17):
        for rows in (1, 3, 8):
            spans = list(strip_ranges(height, rows))
            assert [i for a,b,*_ in spans for i in range(a,b)] == list(range(height))
            for a,b,lo,hi,top,bottom in spans:
                assert hi-lo+top+bottom-2 == b-a


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_vae_strips_use_global_norm_statistics():
    from backend.quant_ops import ck
    if not hasattr(ck, "group_norm_stats3d"):
        pytest.skip("native kitchen ops unavailable")
    device = torch.device("cuda")
    norm = torch.nn.GroupNorm(4, 32).to(device, dtype=torch.float16).eval()
    conv = torch.nn.Conv2d(32, 16, 3, padding=1).to(device, dtype=torch.float16).eval()
    x = torch.randn((1,32,71,64), device=device, dtype=torch.float16).contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        ref = conv(torch.nn.functional.silu(norm(x)))
        out = native_norm_conv(x, norm, conv, 17, ck)
    torch.testing.assert_close(out, ref, rtol=0.02, atol=0.005)
