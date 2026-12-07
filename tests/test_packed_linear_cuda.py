"""Run on a CUDA SM86/SM89 host with Forge's pinned dependencies installed."""
import pytest
import torch
import torch.nn.functional as F

from backend.packed_linear_kernels import supported_device, try_gguf_gemm, try_int8_gemm, gguf_block_bytes


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    target = torch.device("cuda", torch.cuda.current_device())
    if not supported_device(target):
        pytest.skip("Triton and SM86/SM89 required")
    return target


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("qtype,baked", [
    ("Q2_K", False), ("Q3_K", False), ("Q4_K", False),
    ("Q4_K", True), ("Q5_K", False), ("Q6_K", False),
    ("Q4_0", False), ("Q4_0", True), ("Q8_0", False), ("Q8_0", True),
])
@torch.inference_mode()
def test_fused_kquant_matches_forge_decode(device, qtype, baked, dtype):
    from gguf import GGMLQuantizationType
    from backend.operations_gguf import ParameterGGUF, dequantize_tensor

    torch.manual_seed(17)
    n, k = 64, 512
    from backend.packed_linear_kernels import gguf_block_size
    raw = torch.randint(0, 256, (n * k // gguf_block_size(qtype), gguf_block_bytes(qtype, False)), dtype=torch.uint8)
    scale_offsets = {"Q2_K": (80, 82), "Q3_K": (108,), "Q4_K": (0, 2),
                     "Q5_K": (0, 2), "Q6_K": (208,), "Q4_0": (0,), "Q8_0": (0,)}
    for i, offset in enumerate(scale_offsets[qtype]):
        raw[:, offset:offset + 2] = torch.tensor([0.0078125 / (i + 1)], dtype=torch.float16).view(torch.uint8)
    if qtype == "Q6_K":
        raw[:, 192:208] = torch.randint(0, 16, (raw.shape[0], 16), dtype=torch.uint8)
    raw = raw.to(device)
    parameter = ParameterGGUF(raw.clone(), tensor_type=GGMLQuantizationType[qtype], tensor_shape=(n, k))
    parameter.computation_dtype = dtype
    dense = dequantize_tensor(parameter)
    packed = parameter.data if baked else raw
    if packed.dtype == torch.int8:
        packed = packed.view(torch.uint8)
    assert parameter.baked
    x = (torch.randn(1, 37, k, device=device) * .1).to(dtype)
    bias = (torch.randn(n, device=device) * .1).to(dtype)
    out = try_gguf_gemm(x, packed, (n, k), qtype, baked, bias)
    assert out is not None, "admitted Triton route declined"
    # FP32 CPU reference avoids TF32 and reduced-precision cuBLAS settings.
    expected = F.linear(x.cpu().float(), dense.cpu().float(), bias.cpu().float()).to(dtype)
    torch.testing.assert_close(out.cpu(), expected, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("per_channel", [False, True])
@torch.inference_mode()
def test_fused_int8_matches_pinned_eager_epilogue(device, dtype, per_channel):
    torch.manual_seed(9)
    m, n, k = 38, 64, 128
    x = torch.empty((2, 19, k), device=device, dtype=dtype)
    q = torch.randint(-127, 128, (m, k), dtype=torch.int8).to(device)
    w = torch.randint(-128, 128, (n, k), dtype=torch.int8).to(device)
    row = torch.rand(m, 1, device=device, dtype=torch.float32) * .02
    scale = torch.rand(n if per_channel else 1, device=device, dtype=torch.float32) * .02
    bias = torch.randn(n, device=device, dtype=dtype)
    out = try_int8_gemm(x, q, w, row, scale, bias)
    assert out is not None, "admitted Triton route declined"
    acc = (q.cpu().int() @ w.cpu().int().T).to(device)
    expected = ((acc.float() * (row * scale.reshape(1, -1))).to(dtype) + bias).reshape(2, 19, n)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_invalid_layouts_decline_without_launch(device):
    x = torch.zeros(32, 256, device=device, dtype=torch.float16)
    raw = torch.zeros(31, 144, device=device, dtype=torch.uint8)
    assert try_gguf_gemm(x, raw, (31, 256), "Q4_K", False) is None
    q = torch.zeros(32, 256, device=device, dtype=torch.int8)
    weight = torch.zeros(64, 256, device=device, dtype=torch.int8)
    row = torch.ones(32, device=device)
    assert try_int8_gemm(x, q, weight, row, torch.ones(2, device=device)) is None
