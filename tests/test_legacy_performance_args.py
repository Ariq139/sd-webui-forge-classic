import pytest

from backend.args import configure_legacy_performance, parser, _LEGACY_SWITCHES, _LEGACY_BUDGETS


@pytest.mark.parametrize("flags, expected", [
    (["--cuda-malloc"], "async"),
    (["--expandable-segments"], "expandable"),
    (["--cuda-malloc", "--expandable-segments"], "async"),
    (["--cuda-allocator", "native", "--cuda-malloc"], "native"),
    (["--expandable-segments", "--cuda-allocator", "async"], "async"),
])
def test_allocator_aliases_and_explicit_precedence(flags, expected):
    with pytest.warns(FutureWarning, match="Deprecated allocator"):
        parsed = configure_legacy_performance(parser.parse_args(flags))
    assert parsed.cuda_allocator == expected


def test_all_retired_flags_are_accepted_without_enabling_experiments():
    flags = ["--" + name for name in _LEGACY_SWITCHES]
    for name in _LEGACY_BUDGETS:
        flags.extend(["--" + name, "64"])
    flags.extend(["--cuda-stream", "4"])
    with pytest.warns(FutureWarning, match="Retired performance flags"):
        parsed = configure_legacy_performance(parser.parse_args(flags))
    assert not parsed.experimental_performance
    assert not parsed.disable_auto_performance
    assert parsed.cuda_allocator == "native"
    assert "--cuda-stream" not in parser.format_help()


def test_stream_optional_value_and_unknown_flag():
    with pytest.warns(FutureWarning, match="cuda-stream"):
        configure_legacy_performance(parser.parse_args(["--cuda-stream"]))
    with pytest.raises(SystemExit):
        parser.parse_args(["--unknown-legacy-feature"])

@pytest.mark.parametrize("flags", [
    ["--experimental"],
    ["--experimental-performance"],
    ["--experimental-comfy-memory"],
    ["--experimental", "--experimental-performance", "--experimental-comfy-memory"],
    ["--experimental-performance", "--experimental-comfy-memory"],
])
def test_experimental_memory_alias_uses_one_profile(flags):
    parsed = parser.parse_args(flags)
    assert parsed.experimental_performance and not parsed.disable_auto_performance


@pytest.mark.parametrize("flag", ["--experimental", "--experimental-performance", "--experimental-comfy-memory"])
def test_experimental_alias_conflicts_with_baseline_optout(flag):
    with pytest.raises(SystemExit):
        parser.parse_args(["--disable-auto-performance", flag])
