"""localize_hrfs only uses HRFs that match the requested context.

It used to ignore context and attach the nearest HRF from any study.
"""

import json
import warnings

import mne
import numpy as np
import pytest

import hrfunc
from hrfunc.hrtree import HRF, tree

NAMES = ["S1_D1 hbo", "S1_D1 hbr", "S2_D2 hbo", "S2_D2 hbr"]


def _scan():
    """Two pairs of optodes, 5 cm apart."""
    info = mne.create_info(NAMES, 1.0, ["hbo", "hbr"] * 2)
    for ch, x in zip(info["chs"], [0.01, 0.01, 0.06, 0.06]):
        ch["loc"][:3] = x
    return mne.io.RawArray(np.zeros((4, 50)), info, verbose="ERROR")


def _library(tmp_path, suffix):
    """Per optode: a flanker HRF on it (peak 1) and a rest HRF 2 mm away (peak 2).
    The gonogo HRF (peak 3) is only near the first optode."""
    def entry(x, peak, **context):
        return {"hrf_mean": [0.0, peak, 0.0], "hrf_std": [0.1] * 3, "sfreq": 1.0,
                "location": [x] * 3, "estimates": [], "locations": [],
                "context": {"method": "toeplitz", "duration": 3.0, **context}}
    path = tmp_path / f"{suffix}.json"
    path.write_text(json.dumps({
        f"s1_d1_{suffix}-a": entry(0.01, 1.0, task="flanker", age_range=[4, 7]),
        f"s2_d2_{suffix}-a": entry(0.06, 1.0, task="flanker", age_range=[4, 7]),
        f"s3_d3_{suffix}-b": entry(0.011, 2.0, task="rest", study="flanker"),
        f"s4_d4_{suffix}-b": entry(0.061, 2.0, task="rest", study="flanker"),
        f"s5_d5_{suffix}-c": entry(0.012, 3.0, task="gonogo", age_range=[8, 12]),
    }))
    return tree(str(path))


@pytest.fixture
def montage(tmp_path):
    m = hrfunc.montage(_scan())
    m.hbo_tree, m.hbr_tree = _library(tmp_path, "hbo"), _library(tmp_path, "hbr")
    return m


def _peaks(m):
    return [None if c.context["method"] == "canonical" else float(max(c.trace))
            for c in m.channels.values()]


@pytest.mark.parametrize("context, peaks", [
    ({}, [1, 1, 1, 1]),
    ({"task": None}, [1, 1, 1, 1]),
    ({"task": "rest"}, [2, 2, 2, 2]),
    ({"task": ["rest", "gonogo"]}, [2, 2, 2, 2]),
    ({"study": "flanker"}, [2, 2, 2, 2]),  # compared key by key, not with task
    ({"age_range": [7, 8]}, [1, 1, 1, 1]),
    ({"duration": 20.0}, [1, 1, 1, 1]),  # a length, not a search term
])
def test_nearest_matching_hrf_is_used(montage, context, peaks):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        montage.localize_hrfs(max_distance=0.01, **context)
    assert _peaks(montage) == peaks


def test_channels_without_a_match_use_the_canonical_hrf(montage):
    with pytest.warns(UserWarning, match="2 of 4 channels use the canonical HRF"):
        montage.localize_hrfs(max_distance=0.01, task="gonogo")
    assert _peaks(montage) == [3, 3, None, None]
    canonical = montage.hbr_tree.get_canonical_hrf(False, 1.0, 30.0)
    np.testing.assert_array_equal(montage.channels["s2_d2_hbr"].trace, canonical.trace)


def test_unavailable_task_warns_and_names_what_exists(montage):
    with pytest.warns(UserWarning, match="4 of 4.*'flanker', 'gonogo', 'rest'"):
        montage.localize_hrfs(max_distance=0.01, task="stroop")
    assert _peaks(montage) == [None] * 4
    # A later search isn't still marked canonical.
    montage.localize_hrfs(max_distance=0.01, task="flanker")
    assert _peaks(montage) == [1, 1, 1, 1]


def test_unknown_key_raises_and_changes_nothing(montage):
    with pytest.raises(ValueError, match="age"):
        montage.localize_hrfs(age=[5, 6])
    assert all(len(c.trace) == 0 for c in montage.channels.values())


def test_function_passes_context_to_the_search():
    with pytest.warns(UserWarning, match="4 of 4"):
        m = hrfunc.localize_hrfs(_scan(), max_distance=10, task="no_such_task")
    assert _peaks(m) == [None] * 4
    with pytest.raises(ValueError, match="age"):
        hrfunc.localize_hrfs(_scan(), age=[5, 6])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = hrfunc.localize_hrfs(_scan(), max_distance=10, task="flanker")
    assert None not in _peaks(m)


def test_filtered_search_matches_brute_force():
    """The k-d tree must not prune a branch because of an HRF that is filtered out."""
    rng = np.random.default_rng(0)
    t = tree()
    nodes = []
    for i, loc in enumerate(rng.uniform(-0.1, 0.1, (200, 3))):
        nodes.append(t.insert(HRF("d", f"s{i}_d1_hbo", 3.0, 1.0, [0, 1, 0], [0, 0, 0], loc,
                                  context={"task": "ab"[i % 2]})))
    for loc in rng.uniform(-0.1, 0.1, (100, 3)):
        probe = HRF("d", "s1_d1_hbo", 3.0, 1.0, [], [], loc)
        best = min((n for n in nodes if n.context["task"] == "b"),
                   key=lambda n: np.linalg.norm(np.subtract([n.x, n.y, n.z], loc)))
        assert t.nearest_neighbor(probe, 1.0, filters={"task": ["b"]})[0] is best
