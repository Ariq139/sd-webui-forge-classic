"""Guarded in-place Comfy-Kitchen RMSNorm+RoPE parity and admission tests."""
import pytest
import torch

from backend.ck_rope_policy import can_inplace_ck_rope


def test_inplace_ck_rope_declines_cpu_tensors():
    module = torch.nn.Linear(4, 4).eval()
    q = torch.randn(1, 3, 2, 4)
    k = torch.randn(1, 3, 2, 4)
    with torch.no_grad():
        assert not can_inplace_ck_rope(module, q, k, module)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kind", ("interleaved", "split_half"))
def test_ck_inplace_rope_on_projection_views_matches_regular_kernel(kind):
    from backend.quant_ops import ck
    status = ck.list_backends().get("cuda", {})
    if not status.get("available") or status.get("disabled"):
        pytest.skip("native Comfy-Kitchen CUDA backend unavailable")
    torch.manual_seed(42)
    device, width, heads, length = torch.device("cuda:0"), 64, 8, 128
    packed = torch.randn(1, length, 3 * heads * width,
                         device=device, dtype=torch.float16)
    q, k, v = (piece.view(1, length, heads, width)
               for piece in packed.split(heads * width, dim=-1))
    q_ref, k_ref, v_before = q.clone(), k.clone(), v.clone()
    freqs = torch.randn(1, length, 1, width // 2, 2, 2,
                        device=device, dtype=torch.float32)
    qw = torch.rand(width, device=device, dtype=torch.float32)
    kw = torch.rand(width, device=device, dtype=torch.float32)
    normal_name = "rms_rope" if kind == "interleaved" else "rms_rope_split_half"
    inplace_name = normal_name + "_"
    with torch.inference_mode():
        expected_q, expected_k = getattr(ck, normal_name)(q_ref, k_ref, freqs, qw, kw)
        result_q, result_k = getattr(ck, inplace_name)(q, k, freqs, qw, kw)
    torch.testing.assert_close(result_q, expected_q, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(result_k, expected_k, rtol=1e-3, atol=1e-3)
    # Mutating q and k must not change the disjoint fused-projection V view.
    torch.testing.assert_close(v, v_before, rtol=0, atol=0)
    assert result_q.data_ptr() == q.data_ptr()
    assert result_k.data_ptr() == k.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_ck_single_rope_inplace_matches_gqa_views():
    from backend.quant_ops import ck
    status = ck.list_backends().get("cuda", {})
    if not status.get("available") or status.get("disabled"):
        pytest.skip("native CK CUDA backend unavailable")
    device = torch.device("cuda:0")
    length, dim = 192, 128
    packed = torch.randn(1, length, (16 + 2 * 4) * dim,
                         device=device, dtype=torch.float16)
    qraw, kraw, _ = packed.split([16 * dim, 4 * dim, 4 * dim], dim=-1)
    q, k = qraw.view(1, length, 16, dim), kraw.view(1, length, 4, dim)
    f = torch.randn(1, length, 1, dim // 2, 2, 2, device=device)
    weight = torch.rand(dim, device=device)
    with torch.inference_mode():
        expected_q, expected_k = ck.rms_rope1(q.clone(), f, weight), ck.rms_rope1(k.clone(), f, weight)
        result_q, result_k = ck.rms_rope1_(q, f, weight), ck.rms_rope1_(k, f, weight)
    torch.testing.assert_close(result_q, expected_q, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(result_k, expected_k, rtol=1e-3, atol=1e-3)
