"""CUDA-only algebra and precision comparisons for complex additive adapters."""
import pytest
import torch
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("kind", ["loha", "lokr"])
def test_factorized_delta_matches_dense(kind):
    from backend.complex_adapter_bypass import factorized_delta
    def r(*shape):
        return torch.randn(shape,device="cuda",dtype=torch.float32)*0.1
    with torch.no_grad():
        if kind == "loha":
            a,b,c,d = r(13,2),r(2,12),r(13,3),r(3,12)
            weight = (a@b)*(c@d)
            plan = ("loha",(a,b,c,d,None,None),1.0,())
        else:
            a,b = r(3,4),r(5,3)
            weight = torch.kron(a,b)
            plan = ("lokr",(a,b,None,None,None,None,None),1.0,(tuple(a.shape),tuple(b.shape)))
        x = r(2,7,12)
        torch.testing.assert_close(factorized_delta(x,plan),torch.nn.functional.linear(x,weight),
                                   rtol=0.005,atol=0.0001)
