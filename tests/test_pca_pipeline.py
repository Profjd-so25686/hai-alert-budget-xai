"""Unit tests for data loading, the PCA detector and tuning, on small synthetic data."""
import numpy as np
import pandas as pd
import pytest

from haistudy.data import load_file, load_split, read_raw
from haistudy.detectors import PCADetector
from haistudy.tuning import evaluate, select

T0 = pd.Timestamp("2020-07-11 00:00:00")


# ---------- data ----------

def fake_hai(path, name, seconds=600, attack=None):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "time": pd.date_range(T0, periods=seconds, freq="s").strftime("%Y-%m-%d %H:%M:%S"),
        "P1_A": rng.normal(size=seconds),
        "P1_B": np.full(seconds, 3.0),
        "attack": 0,
    })
    if attack is not None:
        df.loc[attack, "attack"] = 1
    path.mkdir(parents=True, exist_ok=True)
    df.to_csv(path / f"{name}.csv.gz", index=False)


def test_held_out_files_are_refused_without_the_guard(tmp_path):
    for name in ("test3", "test4", "test5"):
        with pytest.raises(PermissionError):
            read_raw(name, raw=tmp_path)
        with pytest.raises(PermissionError):
            load_file(name, raw=tmp_path, derived=tmp_path)


def test_unknown_file_is_refused(tmp_path):
    with pytest.raises(ValueError):
        read_raw("train9", raw=tmp_path)


def test_load_file_caches_windows_events_and_hours(tmp_path):
    raw, derived = tmp_path / "raw", tmp_path / "derived"
    fake_hai(raw, "test1", attack=range(300, 360))
    a = load_file("test1", raw=raw, derived=derived)
    assert (derived / "test1.windows.parquet").exists()
    assert a["features"].shape == (55, 10)                    # (600 - 60) / 10 + 1 windows, 2 tags x 5
    assert list(a["meta"].columns) == ["file", "start", "end", "attack"]
    assert (a["meta"]["file"] == "test1").all()
    assert len(a["events"]) == 1
    assert a["normal_hours"] == pytest.approx(540 / 3600)
    (raw / "test1.csv.gz").unlink()                           # second call must not need the raw file
    b = load_file("test1", raw=raw, derived=derived)
    pd.testing.assert_frame_equal(a["features"], b["features"])
    pd.testing.assert_frame_equal(a["meta"], b["meta"])


def test_load_split_stacks_files_in_order(tmp_path):
    raw, derived = tmp_path / "raw", tmp_path / "derived"
    fake_hai(raw, "test1", attack=range(300, 360))
    fake_hai(raw, "test2", seconds=300)
    s = load_split(["test1", "test2"], raw=raw, derived=derived)
    assert s["meta"]["file"].tolist() == ["test1"] * 55 + ["test2"] * 25
    assert s["normal_hours"] == pytest.approx((540 + 300) / 3600)


# ---------- PCA ----------

def low_rank(n=2000, d=20, k=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, k)) @ rng.normal(size=(k, d)) + 0.01 * rng.normal(size=(n, d))


def test_pca_scores_off_subspace_windows_higher():
    X = low_rank()
    det = PCADetector(0.95).fit(X)
    assert det.n_components == 3
    normal = det.score(X[:100])
    odd = det.score(X[:100] + np.random.default_rng(1).normal(size=(100, 20)))
    assert normal.max() < odd.min()


def test_pca_components_grow_with_variance_and_fit_is_deterministic():
    X = np.random.default_rng(2).normal(size=(500, 15)) * np.linspace(5, 1, 15)
    n = [PCADetector(v).fit(X).n_components for v in (0.90, 0.95, 0.99)]
    assert n == sorted(n) and n[0] < n[-1]
    a, b = PCADetector(0.95).fit(X), PCADetector(0.95).fit(X)
    np.testing.assert_array_equal(a.score(X), b.score(X))


def test_pca_rejects_bad_settings_and_unfitted_use():
    with pytest.raises(ValueError):
        PCADetector(1.5)
    with pytest.raises(RuntimeError):
        PCADetector(0.9).score(np.zeros((2, 3)))


# ---------- tuning ----------

def windows(n, attack_at=()):
    start = T0 + pd.to_timedelta(np.arange(n) * 10, unit="s")
    att = np.zeros(n, bool)
    att[list(attack_at)] = True
    return pd.DataFrame({"file": "test1", "start": start, "end": start + pd.Timedelta(seconds=59), "attack": att})


def test_evaluate_detects_a_clear_attack_within_budget():
    n = 12 * 360
    meta = windows(n, attack_at=range(2000, 2010))
    events = pd.DataFrame({"file": ["test1", "test1"], "event": [1, 2],
                           "start": [meta["start"][2005], T0 + pd.Timedelta(hours=11)],
                           "end": [meta["start"][2006], T0 + pd.Timedelta(hours=11, seconds=30)]})
    scores = np.random.default_rng(3).normal(size=n)
    scores[2000:2010] = 50                                    # first attack stands out; second does not
    r = evaluate(scores, meta, events, normal_hours_total=12)
    assert r["events_detected"] == 1 and r["event_recall"] == 0.5
    assert r["peak_false_alerts_12h"] <= 5
    assert r["detected_event_ids"] == ["test1:1"]


def test_evaluate_handles_no_detected_events():
    n = 12 * 360
    meta = windows(n)
    events = pd.DataFrame({"file": ["test1"], "event": [1],
                           "start": [T0 + pd.Timedelta(hours=5)], "end": [T0 + pd.Timedelta(hours=5, seconds=20)]})
    r = evaluate(np.random.default_rng(4).normal(size=n), meta, events, normal_hours_total=12)
    assert r["events_detected"] == 0 and r["detected_event_ids"] == []


def test_select_prefers_recall_then_auprc_then_simplicity():
    rows = [{"events_detected": 10, "auprc": 0.9, "complexity": 30},
            {"events_detected": 12, "auprc": 0.6, "complexity": 50},
            {"events_detected": 12, "auprc": 0.5, "complexity": 20}]
    assert select(rows)["complexity"] == 50                   # AUPRC decides, not simplicity
    rows[2]["auprc"] = 0.6
    assert select(rows)["complexity"] == 20                   # a tie on both goes to the simpler