from types import SimpleNamespace

import torch

from backend.fit_plan_cache import MIB, admit_cached_plan, cached_fit_rows, geometry, plan_key


def loading():
    return [(size*MIB, size*MIB, f"diffusion_model.blocks.{i}", SimpleNamespace(parameters_manual_cast=True),
             {"weight": torch.nn.Parameter(torch.zeros(1))}) for i, size in enumerate((8, 5, 3, 3, 1))]


def test_replay_validates_unrounded_budget_and_candidate_names():
    rows = geometry(loading(), 16*MIB, 0)
    names = [r[2] for r in rows]
    plan = names[2:]
    assert admit_cached_plan(rows, 16*MIB, 0, plan) == frozenset(plan)
    assert plan_key(rows, 16*MIB, 0) == plan_key(rows, 15*MIB, 0)
    assert admit_cached_plan(rows, 15*MIB, 0, plan) is None
    assert admit_cached_plan(rows, 16*MIB, 0, [names[0], names[2]]) is None
    assert admit_cached_plan(rows, 16*MIB, 0, ["unknown"]) is None
    assert admit_cached_plan(rows, 16*MIB, 0, [names[2], names[2]]) is None
    assert admit_cached_plan(rows, 16*MIB, 0, [names[1]]) is None


def test_cache_hit_and_measured_plan_bypass():
    class Records(dict):
        def set(self, key, value, **kwargs):
            self[key] = value
    records = Records()
    rows = loading()
    plan = frozenset(r[2] for r in rows[2:])
    calls = []
    def planner(*args, **kwargs):
        calls.append(kwargs.get("selected"))
        return plan
    assert cached_fit_rows(rows, 16*MIB, 0, records=records, planner=planner) == plan
    assert cached_fit_rows(rows, 16*MIB, 0, records=records, planner=planner) == plan
    assert calls == [None]
    cached_fit_rows(rows, 16*MIB, 0, selected=plan, records=records, planner=planner)
    assert calls == [None, plan]


def test_aliases_and_live_weights_decline_cache():
    rows = loading()
    rows[1][4]['weight'] = rows[0][4]['weight']
    assert geometry(rows, 16*MIB, 0) is None
    rows = loading()
    rows[0][3].forge_patched_weights = True
    assert geometry(rows, 16*MIB, 0) is None


def test_bad_disk_cache_falls_back_to_planner():
    class Broken:
        def get(self, key):
            raise OSError('unavailable')
    result = object()
    assert cached_fit_rows(loading(), 16*MIB, 0, records=Broken(), planner=lambda *a, **k: result) is result
