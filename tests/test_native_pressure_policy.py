"""Policy and ownership contracts; CUDA parity requires a device run."""
import torch

from backend.native_pressure import MIB, deficit, required_bytes
from backend.file_backed_projection import row_plan, project_rows
from backend.vae_chunk_recovery import finish_remaining


def test_pressure_deficit_and_dense_transfer_size():
    w = torch.empty((128,256),dtype=torch.float16)
    assert required_bytes(w) == 128*256*2
    assert required_bytes(w,torch.float32) == 128*256*4
    assert deficit(512*MIB,256*MIB,256*MIB) == 0
    assert deficit(480*MIB,256*MIB,256*MIB) == 32*MIB


def test_mapped_projection_plan_is_pressure_only():
    # 128 MiB weight, 8 MiB output, affordable smaller row tile.
    assert row_plan(8192,8192,512,2,576*MIB) > 0
    assert row_plan(8192,8192,512,2,800*MIB) == 0
    assert row_plan(8192,8192,512,2,512*MIB) == 0


def test_row_projection_keeps_complete_inner_dimension():
    x = torch.arange(40,dtype=torch.float32).reshape(2,4,5)/32
    w = torch.arange(35,dtype=torch.float32).reshape(7,5)/32
    b = torch.arange(7,dtype=torch.float32)
    result = project_rows(x,w,b,3,lambda value:value)
    torch.testing.assert_close(result,torch.nn.functional.linear(x,w,b))


def test_recover_whole_video_items_not_frames():
    source = torch.arange(120,dtype=torch.float32).reshape(3,2,4,5,1)
    output = torch.empty_like(source)
    output[:1] = source[:1]*2
    seen=[]
    def run(chunk):
        seen.append(tuple(chunk.shape))
        return chunk*2
    assert finish_remaining(output,1,source,run,1) is output
    assert seen == [(1,2,4,5,1),(1,2,4,5,1)]
    torch.testing.assert_close(output,source*2)
