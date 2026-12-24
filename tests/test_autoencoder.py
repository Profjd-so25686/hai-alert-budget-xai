"""Unit tests for the autoencoder and the gap-filling rule, on synthetic data."""
import json

import numpy as np
import pandas as pd
import pytest

from haistudy.autoencoder import AutoencoderDetector
from haistudy.data import load_file
from haistudy.windows import fill_short_gaps, make_windows


def low_rank(n=2000, d=20, k=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, k)) @ np.random.default_rng(9).normal(size=(k, d)) + 0.05 * rng.normal(size=(n, d))


def small(seed=101, layers=1, **kw):
    kw = {"max_epochs": 15, "threads": 1, **kw}
    return AutoencoderDetector(4, layers, seed, **kw).fit(low_rank(), low_rank(500, seed=1))


@pytest.mark.parametrize("layers,sizes", [(1, [20, 64, 4, 64, 20]), (2, [20, 64, 64, 4, 64, 64, 20])])
def test_network_layout(layers, sizes):
    lin = [m for m in AutoencoderDetector(4, layers, 101)._build(20) if hasattr(m, "in_features")]
    assert [lin[0].in_features] + [m.out_features for m in lin] == sizes


def test_unusual_windows_score_higher():
    det = small(max_epochs=40)
    normal = low_rank(200, seed=2)
    odd = normal + 3 * np.random.default_rng(3).normal(size=normal.shape)
    assert np.median(det.score(odd)) > 5 * np.median(det.score(normal))


def test_same_seed_repeats_and_different_seed_differs():
    X = low_rank(50, seed=4)
    a, b, c = small(101).score(X), small(101).score(X), small(202).score(X)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_early_stopping_keeps_the_best_epoch():
    X_stop = low_rank(500, seed=1)
    # A very high learning rate makes the loss bounce, so training must stop early.
    det = AutoencoderDetector(4, 1, 101, learning_rate=0.05, patience=3, max_epochs=200, threads=1)
    det.fit(low_rank(), X_stop)
    assert len(det.history) == det.best_epoch + 3 < 200
    assert det.score(X_stop).mean() == pytest.approx(min(det.history))


def test_unfitted_autoencoder_is_refused():
    with pytest.raises(RuntimeError):
        AutoencoderDetector(8, 1, 101).score(np.zeros((2, 3)))


def recording(drop=()):
    df = pd.DataFrame({"time": pd.date_range("2020-07-11", periods=300, freq="s"),
                       "P1_A": np.arange(300.0), "attack": 0})
    return df.drop(index=list(drop)).reset_index(drop=True)


def test_gaps_of_up_to_five_seconds_are_forward_filled():
    filled, counts = fill_short_gaps(recording(range(100, 105)))          # five seconds missing
    assert counts == {"short_gaps_filled": 1, "seconds_filled": 5, "long_gaps": 0}
    pd.testing.assert_series_equal(filled["time"], recording()["time"], check_dtype=False)
    assert filled["P1_A"].iloc[99:106].tolist() == [99] * 6 + [105]
    assert len(make_windows(filled)[0]) == len(make_windows(recording())[0])


def test_longer_gaps_are_left_and_a_clean_recording_is_unchanged():
    gappy = recording(range(100, 106))                                    # six seconds missing
    same, counts = fill_short_gaps(gappy)
    assert same is gappy and counts["long_gaps"] == 1
    clean = recording()
    assert fill_short_gaps(clean)[0] is clean


def test_old_cache_is_rebuilt_and_dropped_windows_are_counted(tmp_path):
    raw, derived = tmp_path / "raw", tmp_path / "derived"
    raw.mkdir()
    recording(range(100, 110)).to_csv(raw / "test1.csv.gz", index=False)
    first = load_file("test1", raw=raw, derived=derived)
    assert first["gaps"]["windows_dropped"] == 25 - len(first["features"]) > 0
    info = derived / "test1.info.json"
    old = json.loads(info.read_text())
    del old["gaps"]
    info.write_text(json.dumps(old))                                      # as written before the rule
    assert load_file("test1", raw=raw, derived=derived)["gaps"] == first["gaps"]
