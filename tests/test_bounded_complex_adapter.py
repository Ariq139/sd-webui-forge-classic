"""CUDA-only reference comparisons against existing adapter reconstruction."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_factored_lokr_matches_legacy(dtype):
    from modules_forge.packages.comfy.weight_adapter.lokr import LoKrAdapter
    from backend.bounded_complex_adapter import plan_adapter, reconstruct
    def r(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.float32) * 0.1
    adapter = LoKrAdapter(set(), (None,None,3.0,r(3,2),r(2,2),r(5,3),r(3,4),None,None))
    weight = r(15,8).to(dtype)
    with torch.no_grad():
        reference = adapter.calculate_weight(weight.clone(), "test", 0.5, 1.0, None, lambda x:x)
        plan = plan_adapter(adapter, tuple(weight.shape), 0.5)
        result = reconstruct(weight, plan, 4)
        torch.testing.assert_close(result,reference,rtol=0.01,atol=0.002)


def test_cp_loha_matches_legacy():
    from modules_forge.packages.comfy.weight_adapter.loha import LoHaAdapter
    from backend.bounded_complex_adapter import plan_adapter, reconstruct
    def r(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.float32)*0.1
    adapter = LoHaAdapter(set(), (r(2,5),r(3,4),2.0,r(2,5),r(3,4),r(2,3,3,3),r(2,3,3,3),None))
    weight = r(5,4,3,3)
    with torch.no_grad():
        reference = adapter.calculate_weight(weight.clone(), "test", 0.75, 1.0, None, lambda x:x)
        result = reconstruct(weight,plan_adapter(adapter,tuple(weight.shape),0.75),2)
        torch.testing.assert_close(result,reference,rtol=1e-4,atol=1e-5)
