"""montage.branch() filters channels on their own HRF context.

It used to copy every channel and only change the new montage's context.
"""

import json
import warnings

import numpy as np
import pytest

from hrfunc.hrfunc import load_montage


def _entry(loc, **context):
    trace = [0.0, 0.5, 1.0, 0.5, 0.0]
    return {
        "hrf_mean": trace, "hrf_std": [0.1] * 5, "sfreq": 1.0,
        "location": [loc, loc, loc],
        "context": {"duration": 5.0, **context},
        "estimates": [trace, trace], "locations": [[loc] * 3] * 2,
        "estimate_sources": ["scan_a", "scan_b"],
    }


@pytest.fixture
def mixed(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({
        "s1_d1_hbo-a": _entry(0.01, task="flanker", stimulus="arrows", age_range=[18, 35]),
        "s1_d1_hbr-a": _entry(0.02, task="flanker", stimulus="letters"),
        "s1_d2_hbo-b": _entry(0.03, task="gonogo", stimulus="arrows"),
        "s1_d3_hbo-c": _entry(0.04, task="rest", study="flanker"),
        "s1_d4_hbo-d": _entry(0.05),
    }))
    return load_montage(str(path), rich=True)


@pytest.mark.parametrize("filters, expected", [
    ({"task": "flanker"}, {"s1_d1_hbo", "s1_d1_hbr"}),
    ({"task": ["flanker", "gonogo"]}, {"s1_d1_hbo", "s1_d1_hbr", "s1_d2_hbo"}),
    ({"task": "flanker", "stimulus": "arrows"}, {"s1_d1_hbo"}),
    ({"age_range": 18}, {"s1_d1_hbo"}),
    ({"age_range": [35, 60]}, {"s1_d1_hbo"}),
    ({"task": "gonogo", "stimulus": None}, {"s1_d2_hbo"}),
])
def test_keeps_only_matching_channels(mixed, filters, expected):
    branch = mixed.branch(**filters)
    assert set(branch.channels) == expected
    assert set(branch.hbo_channels) == {c for c in expected if c.endswith("hbo")}
    assert set(branch.hbr_channels) == {c for c in expected if c.endswith("hbr")}
    # The branch's own tree, which save() writes, holds the same channels.
    assert len(branch.gather(branch.root)) == len(expected)


def test_no_filter_copies_everything(mixed):
    assert set(mixed.branch().channels) == set(mixed.channels)
    assert set(mixed.branch(task=None).channels) == set(mixed.channels)


def test_no_match_is_empty_and_warns(mixed):
    with pytest.warns(UserWarning, match="no channel matches"):
        branch = mixed.branch(task="nback")
    assert branch.channels == {} and branch.hbo_channels == [] and branch.root is None


def test_montage_level_context_is_not_a_fallback(mixed):
    for node in mixed.channels.values():
        node.context["task"] = None
    mixed.context["task"] = "flanker"
    with pytest.warns(UserWarning, match="not copied to the channels"):
        assert mixed.branch(task="flanker").channels == {}


def test_unknown_key_raises(mixed):
    with pytest.raises(ValueError, match="demographic"):
        mixed.branch(demographic="adults")


def test_global_average_is_dropped_and_can_be_rebuilt(mixed):
    mixed.generate_distribution()
    assert "global_hbo" in mixed.channels
    branch = mixed.branch(duration=5.0)
    assert not any("global" in ch for ch in branch.channels)
    branch.generate_distribution()
    assert "global_hbo" in branch.channels


def test_source_is_unchanged_and_copies_are_independent(mixed):
    context, channels = dict(mixed.context), list(mixed.channels)
    branch = mixed.branch(task="flanker")
    branch.channels["s1_d1_hbo"].trace[:] = 99
    branch.channels["s1_d1_hbo"].estimates.clear()
    assert mixed.context == context and list(mixed.channels) == channels
    assert mixed.context["task"] is None and branch.context["task"] == "flanker"
    assert np.max(mixed.channels["s1_d1_hbo"].trace) == 1.0
    assert len(mixed.channels["s1_d1_hbo"].estimates) == 2


def test_successive_branches_do_not_inherit_filters(mixed):
    mixed.branch(task="flanker")
    assert mixed.branch(stimulus="arrows").context["task"] is None


def test_estimate_sources_survive_so_a_scan_can_be_removed(mixed):
    branch = mixed.branch(task="flanker")
    assert branch.remove_source("scan_a") == 2
    assert branch.channels["s1_d1_hbo"].estimate_sources == ["scan_b"]
    assert mixed.channels["s1_d1_hbo"].estimate_sources == ["scan_a", "scan_b"]


def test_matching_branch_does_not_warn(mixed):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mixed.branch(task="flanker")
