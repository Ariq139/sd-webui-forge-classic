from types import SimpleNamespace

from backend.multi_gpu.batch_split_cache import BatchSplitCache, workload_key


def profile():
    return SimpleNamespace(candidate=3, balanced=2, selected=3, samples=3, measurements={2: [(10, 10)] * 3, 3: [(7, 7)] * 3})


def test_only_complete_measurements_are_cached():
    cache = BatchSplitCache()
    p = profile()
    p.measurements[3].pop()
    assert not cache.remember("shape", p)
    p.measurements[3].append((7, 7))
    assert cache.remember("shape", p)
    assert cache.lookup("shape", lambda n: n == 3) == 3
    assert cache.lookup("shape", lambda n: False) is None
    assert cache.lookup("shape", lambda n: True) is None


def test_invalid_measurement_and_bounded_cache():
    cache = BatchSplitCache(limit=2)
    p = profile()
    p.measurements[3][0] = (float("nan"), 1)
    assert not cache.remember("bad", p)
    for key in ("a", "b", "c"):
        assert cache.remember(key, profile())
    assert list(cache.entries) == ["b", "c"]
    cache.discard("b")
    assert cache.lookup("b", lambda n: True) is None


def test_workload_key_distinguishes_conditioning_shapes():
    tensor = lambda shape: SimpleNamespace(shape=shape, dtype="float16")
    x = tensor((4, 16, 32, 32))
    cond = lambda tokens: [{"model_conds": {"c": SimpleNamespace(cond=tensor((4, tokens, 64)))}}]
    assert workload_key(x, cond(10)) == workload_key(x, cond(10))
    assert workload_key(x, cond(10)) != workload_key(x, cond(20))
    assert workload_key(x, []) is None
