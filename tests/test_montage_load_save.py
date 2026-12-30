"""A loaded montage can be saved again, and repeated channels are not lost.

load_montage used to fill only hbo_tree / hbr_tree while save() read the
montage's own (empty) tree, so load + save wrote ``{}``.
"""

import json
import warnings

import numpy as np
import pytest

from hrfunc.hrfunc import load_montage


def _entry(loc, trace, **context):
    return {
        "hrf_mean": trace, "hrf_std": [0.1] * 3, "location": [loc] * 3,
        "oxygenation": True, "sfreq": 1.0,
        "context": {"duration": 3.0, **context},
        "estimates": [trace, trace], "locations": [[loc] * 3] * 2,
        "estimate_sources": ["scan_a", "scan_b"],
    }


def _write(tmp_path, entries):
    path = tmp_path / "in.json"
    path.write_text(json.dumps(entries))
    return str(path)


def _saved(montage, tmp_path):
    out = tmp_path / "out.json"
    montage.save(str(out))
    return json.loads(out.read_text())


@pytest.fixture
def simple(tmp_path):
    return _write(tmp_path, {
        "s1_d1_hbo-a": _entry(0.01, [0.0, 1.0, 0.0], task="flanker"),
        "s1_d1_hbr-a": {**_entry(0.01, [0.0, -1.0, 0.0], task="flanker"), "oxygenation": False},
        "s2_d1_hbo-a": _entry(0.03, [0.0, 2.0, 1.0], task="flanker"),
    })


@pytest.fixture
def repeated(tmp_path):
    return _write(tmp_path, {
        "s1_d1_hbo-a": _entry(0.01, [0.0, 1.0, 0.0], task="flanker"),
        "s1_d1_hbo-b": _entry(0.05, [0.0, 5.0, 0.0], task="rest"),
        "s2_d1_hbo-a": _entry(0.03, [0.0, 2.0, 1.0], task="flanker"),
    })


def test_load_then_save_round_trips(simple, tmp_path):
    with open(simple) as f:
        original = json.load(f)
    assert _saved(load_montage(simple, rich=True), tmp_path) == original


def test_loaded_montage_works_with_correlate_canonical(simple, tmp_path):
    load_montage(simple).correlate_canonical(str(tmp_path / "c.png"))
    assert (tmp_path / "c.png").exists()


def test_loaded_hrfs_stay_findable_in_the_library_trees(simple):
    m = load_montage(simple)
    node, distance = m.hbo_tree.nearest_neighbor(m.channels["s2_d1_hbo"], 1e-6)
    assert distance < 1e-6 and node.trace.tolist() == [0.0, 2.0, 1.0]
    assert node is not m.channels["s2_d1_hbo"]


def test_edits_after_loading_are_saved(simple, tmp_path):
    m = load_montage(simple, rich=True)
    assert m.remove_source("scan_a") == 3
    saved = _saved(m, tmp_path)
    assert saved["s1_d1_hbo-a"]["estimate_sources"] == ["scan_b"]


def test_repeated_channels_warn_and_survive_saving(repeated, tmp_path):
    with pytest.warns(UserWarning, match="s1_d1_hbo"):
        m = load_montage(repeated, rich=True)
    assert list(m.channels) == ["s1_d1_hbo", "s2_d1_hbo"] == m.hbo_channels
    assert m.channels["s1_d1_hbo"].context["task"] == "rest"  # last one, as before
    assert set(_saved(m, tmp_path)) == {"s1_d1_hbo-a", "s1_d1_hbo-b", "s2_d1_hbo-a"}


@pytest.mark.filterwarnings("ignore:load_montage")
def test_branch_finds_either_repeated_channel(repeated):
    m = load_montage(repeated)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        flanker, rest = m.branch(task="flanker"), m.branch(task="rest")
    assert flanker.channels["s1_d1_hbo"].trace[1] == 1.0
    assert set(flanker.channels) == {"s1_d1_hbo", "s2_d1_hbo"}
    assert rest.channels["s1_d1_hbo"].trace[1] == 5.0 and len(rest.channels) == 1


@pytest.mark.filterwarnings("ignore:load_montage")
def test_branch_warns_when_a_channel_is_still_ambiguous(repeated):
    with pytest.warns(UserWarning, match="more than one"):
        branch = load_montage(repeated).branch(task=["flanker", "rest"])
    assert len(branch.gather(branch.root)) == 3


@pytest.mark.filterwarnings("ignore:load_montage")
def test_remove_source_reaches_repeated_channels(repeated, tmp_path):
    m = load_montage(repeated, rich=True)
    assert m.remove_source("scan_a") == 3
    assert all(e["estimate_sources"] == ["scan_b"]
               for k, e in _saved(m, tmp_path).items() if "global" not in k)


def test_global_average_is_recomputed_not_pooled_or_duplicated(simple, tmp_path):
    m = load_montage(simple, rich=True)
    m.generate_distribution()
    m.channels["s1_d1_hbo"].estimates = [[0.0, 3.0, 0.0]]
    m.generate_distribution()
    # Mean of the two HbO channels only: (3 + 2) / 2, not mixed with the old 1.5
    assert m.channels["global_hbo"].trace[1] == 2.5
    saved = _saved(m, tmp_path)
    assert [v["hrf_mean"][1] for k, v in saved.items() if "global_hbo" in k] == [2.5]
    reloaded = load_montage(str(tmp_path / "out.json"), rich=True)
    reloaded.generate_distribution()
    assert np.isclose(reloaded.channels["global_hbo"].trace[1], 2.5)
