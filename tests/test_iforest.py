"""Unit tests for the isolation forest, window AUPRC and event merging, on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from haistudy.alerts import attack_events
from haistudy.detectors import IsolationForestDetector
from haistudy.explain import mean_path_length_by_trees
from haistudy.tuning import window_auprc


def test_unusual_windows_score_higher():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 10))
    det = IsolationForestDetector(100, 256, seed=101).fit(X)
    assert det.score(X[:200] + 8).min() > np.median(det.score(X))
    assert det.score(X[:200] + 8).mean() > det.score(X).max()


def test_score_is_the_negative_mean_path_length():
    X = np.random.default_rng(1).normal(size=(1000, 6))
    det = IsolationForestDetector(50, 128, seed=101).fit(X)
    np.testing.assert_allclose(det.score(X[:50]), -mean_path_length_by_trees(det.forest, X[:50]), atol=1e-6)


def test_same_seed_repeats_and_different_seed_differs():
    X = np.random.default_rng(2).normal(size=(1000, 6))
    a, b, c = (IsolationForestDetector(50, 128, seed=s).fit(X).score(X) for s in (101, 101, 202))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_unfitted_forest_is_refused():
    with pytest.raises(RuntimeError):
        IsolationForestDetector(100, 256, seed=101).score(np.zeros((2, 3)))


def test_window_auprc_known_values():
    meta = pd.DataFrame({"attack": [False, False, True, True]})
    assert window_auprc([1, 2, 3, 4], meta) == pytest.approx(1.0)
    # Ranking from the top: attack, normal, attack, normal, so (1/1 + 2/3) / 2.
    assert window_auprc([1, 3, 2, 4], meta) == pytest.approx(5 / 6)
    assert np.isnan(window_auprc([1, 2], pd.DataFrame({"attack": [False, False]})))


def test_label_runs_under_60_seconds_apart_are_one_event():
    def events(second_start):
        df = pd.DataFrame({"time": pd.date_range("2020-07-11", periods=600, freq="s"), "attack": 0})
        df.loc[100:149, "attack"] = 1                         # first run ends at second 149
        df.loc[second_start:second_start + 40, "attack"] = 1
        return attack_events(df, "f1")
    assert len(events(209)) == 1                              # 59 unlabelled seconds between: one event
    assert len(events(210)) == 2                              # 60 between: two events
    merged = events(209)
    assert merged["start"][0].second == 40 and (merged["end"][0] - merged["start"][0]).seconds == 149
