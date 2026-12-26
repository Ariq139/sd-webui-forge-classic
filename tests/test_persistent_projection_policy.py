import weakref
import torch

from backend.sampling.persistent_invariants import PersistentProjections


def test_persistent_projection_lru_and_weak_ownership():
    cache = PersistentProjections(budget=16,limit=2)
    owner = torch.nn.Module()
    value = torch.ones(2,dtype=torch.float32)
    assert cache.put("first",value,(weakref.ref(owner),))
    assert cache.put("second",value.clone(),(weakref.ref(owner),))
    assert cache.get("first") is value
    assert cache.put("third",value.clone(),(weakref.ref(owner),))
    assert cache.get("second") is None
    assert cache.bytes==16
    del owner
    assert cache.get("first") is None
    assert cache.get("third") is None
    assert cache.bytes==0
