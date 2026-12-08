from contextlib import nullcontext
from backend import preparation_timing as timing
from backend.checkpoint_detection import detect_checkpoint_once


def test_preparation_records_once_and_resets(monkeypatch, capsys):
    monkeypatch.delenv("FORGE_PREP_TIMINGS", raising=False)
    tick = iter(range(100))
    monkeypatch.setattr(timing, "perf_counter", lambda: next(tick))
    with timing.preparation_scope():
        with timing.phase("load"):
            pass
        with timing.phase("load"):
            pass
        with timing.phase("kernel", first=True):
            pass
        with timing.phase("kernel", first=True):
            pass
        timing.finish_preparation()
        with timing.phase("after"):
            pass
        timing.finish_preparation()
    out = capsys.readouterr().out
    assert out.count("Preparation [") == 1
    assert "load=" in out and "(2 calls)" in out and "kernel=" in out
    assert "after=" not in out
    assert timing._CURRENT.get() is None


def test_preparation_failure_and_disabled(monkeypatch, capsys):
    import pytest
    monkeypatch.delenv("FORGE_PREP_TIMINGS", raising=False)
    with pytest.raises(ValueError):
        with timing.preparation_scope():
            raise ValueError("failure")
    assert "failed before first evaluation" in capsys.readouterr().out
    assert timing._CURRENT.get() is None
    monkeypatch.setenv("FORGE_PREP_TIMINGS", "0")
    with timing.preparation_scope():
        timing.finish_preparation()
    assert capsys.readouterr().out == ""


def test_native_checkpoint_fallback_reads_and_converts_once():
    weight = object()
    calls = []
    def read(path, **kwargs):
        calls.append("read")
        return {"diffusers.weight": weight}, {"format": "test"}
    def convert(sd, meta):
        calls.append("convert")
        return sd, meta
    def preprocess(sd):
        return {"prefix." + k: v for k, v in sd.items()}
    def guess(sd):
        if "prefix.native.weight" not in sd:
            raise ModuleNotFoundError()
        return "native"
    def remap(sd, prefix):
        calls.append("remap")
        return {"native.weight": sd.pop("diffusers.weight")}
    out, meta, config = detect_checkpoint_once("model.safetensors", read, convert,
                                               preprocess, guess, remap, lambda _: nullcontext())
    assert calls == ["read", "convert", "remap"]
    assert out == {"prefix.native.weight": weight}
    assert meta == {"format": "test"} and config == "native"


def test_native_checkpoint_does_not_remap_success():
    def remap(*args):
        raise AssertionError("must not remap")
    result = detect_checkpoint_once("model.safetensors", lambda *a, **k: ({"a": 1}, {}),
                                    lambda s, m: (s, m), lambda s: s,
                                    lambda s: "native", remap, lambda _: nullcontext())
    assert result == ({"a": 1}, {}, "native")
