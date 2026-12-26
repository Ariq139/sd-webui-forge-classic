import torch

from backend.packed_weight_merge import merge_row_plan, MIB
from backend.tiled_weight_merge import merge_rows


def test_packed_merge_only_under_pressure():
    assert merge_row_plan(8192,8192,4,16,512*1024,900*MIB)>0
    assert merge_row_plan(8192,8192,4,16,512*1024,3*1024*MIB)==0
    assert merge_row_plan(8192,8192,4,16,512*1024,512*MIB)==0


def test_merge_rows_retains_full_compute_dtype():
    base = torch.arange(30,dtype=torch.float32).reshape(6,5)/16
    up = torch.ones(6,2)
    down = torch.arange(10,dtype=torch.float32).reshape(2,5)/16
    def cast(t,device,dtype,copy=False):
        return t.to(device=device,dtype=dtype,copy=copy)
    result = merge_rows(tuple(base.shape),[(up,down,0.25)],torch.device("cpu"),
                        torch.float32,2,cast,lambda a,b:base[a:b].clone())
    torch.testing.assert_close(result,base+(up@down)*0.25)
    assert result.dtype == torch.float32
