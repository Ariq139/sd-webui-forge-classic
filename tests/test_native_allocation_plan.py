from types import SimpleNamespace

import torch

from backend.native_allocation_plan import plan_inputs,allocate_graph_inputs
from backend.native_pressure import observe_pressure,select_shadows,MIB


def test_static_input_arena_values_and_disjoint_writes():
    device = torch.device("cpu")
    values = {"x":torch.arange(7,dtype=torch.float32),
              "mask":torch.tensor([True,False,True]),
              "mode":["native"]}
    plan = plan_inputs(values,device)
    assert plan == (("x","mask"),259)
    static = allocate_graph_inputs(values,device,plan)
    assert torch.equal(static["x"],values["x"])
    assert torch.equal(static["mask"],values["mask"])
    assert static["mode"] == values["mode"] and static["mode"] is not values["mode"]
    assert static["x"].untyped_storage().data_ptr() == static["mask"].untyped_storage().data_ptr()
    static["x"].zero_()
    assert torch.equal(static["mask"],values["mask"])
    assert torch.equal(values["x"],torch.arange(7,dtype=torch.float32))


def test_plan_rejects_noncontiguous_or_empty():
    device = torch.device("cpu")
    assert plan_inputs({"a":torch.ones(2,3).T,"b":torch.ones(4)},device) is None
    assert plan_inputs({"a":torch.empty(0),"b":torch.ones(4)},device) is None


def test_pressure_observation_is_bounded_and_revision_specific():
    s = SimpleNamespace(native_pressure_observation=None,native_pressure_attempts=0)
    observe_pressure(s,"a","cuda:0",32*MIB)
    assert s.native_pressure_observation is None
    observe_pressure(s,"a","cuda:0",1024*MIB)
    assert s.native_pressure_observation == ("a","cuda:0",256*MIB)
    observe_pressure(s,"b","cuda:0",64*MIB)
    assert s.native_pressure_observation == ("b","cuda:0",64*MIB)
    s.native_pressure_attempts = 2
    observe_pressure(s,"c","cuda:0",128*MIB)
    assert s.native_pressure_observation == ("b","cuda:0",64*MIB)


def test_shadow_selection_is_cost_ranked_and_capped():
    candidates = [("oversized",300*MIB,0),("hot",120*MIB,5),
                  ("cold",96*MIB,0),("small",64*MIB,0)]
    assert select_shadows(candidates,128*MIB) == {"small","cold"}
    assert select_shadows(candidates,1024*MIB) == {"small","cold"}
    assert not select_shadows(candidates,0)
