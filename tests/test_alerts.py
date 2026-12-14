"""Unit tests for the alert rules, on small synthetic window tables with known answers."""
import numpy as np
import pandas as pd
import pytest

from haistudy.alerts import (
    attack_events,
    average_false_alerts,
    calibrate_threshold,
    detected_events,
    merge_alerts,
    normal_hours,
    peak_false_alerts,
)

T0 = pd.Timestamp("2020-07-11 00:00:00")


def windows(n, file="f1", attack_at=(), step=10, length=60, offset_s=0):
    """Window table like make_windows: starts every `step` s; `attack_at` = window indices labelled attack."""
    start = T0 + pd.to_timedelta(offset_s + np.arange(n) * step, unit="s")
    att = np.zeros(n, bool)
    att[list(attack_at)] = True
    return pd.DataFrame({"file": file, "start": start, "end": start + pd.Timedelta(seconds=length - 1), "attack": att})


def test_consecutive_flags_merge_into_one_alert_timed_at_first_window_end():
    meta = windows(20)
    flags = np.zeros(20, bool)
    flags[3:8] = True                       # five overlapping windows
    a = merge_alerts(meta, flags)
    assert len(a) == 1
    assert a["time"].iloc[0] == meta["end"].iloc[3]
    assert a["start"].iloc[0] == meta["start"].iloc[3]
    assert a["end"].iloc[0] == meta["end"].iloc[7]
    assert a["n_windows"].iloc[0] == 5


def test_merge_gap_is_strictly_under_60_seconds():
    meta = windows(30)
    flags = np.zeros(30, bool)
    flags[[0, 5]] = True                    # starts 50 s apart: one alert
    assert len(merge_alerts(meta, flags)) == 1
    flags[:] = False
    flags[[0, 6]] = True                    # starts 60 s apart: two alerts
    assert len(merge_alerts(meta, flags)) == 2


def test_alerts_never_merge_across_files():
    meta = pd.concat([windows(5, "a"), windows(5, "b")], ignore_index=True)
    a = merge_alerts(meta, np.ones(10, bool))
    assert sorted(a["file"]) == ["a", "b"]


def test_alert_is_true_if_any_window_is_labelled_attack():
    meta = windows(20, attack_at=[6])
    flags = np.zeros(20, bool)
    flags[3:8] = True
    flags[15] = True
    a = merge_alerts(meta, flags)
    assert a["is_true"].tolist() == [True, False]


def test_peak_counts_the_busiest_rolling_12_hours_per_file():
    # One false alert every 2 hours for 30 hours: any 12-hour period holds 6.
    starts = T0 + pd.to_timedelta(np.arange(0, 30 * 3600, 2 * 3600), unit="s")
    alerts = pd.DataFrame({"file": "f", "time": starts, "is_true": False})
    assert peak_false_alerts(alerts) == 6
    # Six alerts in one file and six in another never combine.
    two = pd.concat([alerts.iloc[:3].assign(file="a"), alerts.iloc[:3].assign(file="b")])
    assert peak_false_alerts(two) == 3


def test_true_alerts_do_not_count_against_the_budget():
    alerts = pd.DataFrame({"file": "f", "time": [T0] * 4, "is_true": [True, True, False, False]})
    assert peak_false_alerts(alerts) == 2
    assert average_false_alerts(alerts, normal_hours=24) == pytest.approx(1.0)


def test_attack_events_and_detection():
    df = pd.DataFrame({"time": pd.date_range(T0, periods=1000, freq="s").strftime("%Y-%m-%d %H:%M:%S"),
                       "attack": 0})
    df.loc[100:159, "attack"] = 1
    df.loc[600:699, "attack"] = 1
    ev = attack_events(df, "f1")
    assert ev[["start", "end"]].apply(lambda c: c.dt.second + 60 * c.dt.minute).values.tolist() == [[100, 159], [600, 699]]
    assert normal_hours(df) == pytest.approx(840 / 3600)
    alerts = pd.DataFrame({"file": "f1", "time": [T0 + pd.Timedelta(seconds=130)],
                           "start": [T0 + pd.Timedelta(seconds=90)], "end": [T0 + pd.Timedelta(seconds=149)],
                           "n_windows": [1], "is_true": [True]})
    assert detected_events(ev, alerts).tolist() == [True, False]


def test_calibration_stops_at_first_threshold_breaking_the_maximum_rule():
    # 12 hours of normal windows, scores 0 except seven isolated spikes of decreasing height.
    n = 12 * 360
    meta = windows(n)
    scores = np.zeros(n)
    spikes = [4000, 3500, 3000, 2000, 1000, 500, 100]
    for k, i in enumerate(spikes):
        scores[i] = 10 - k                  # heights 10, 9, ..., 4
    thr = calibrate_threshold(scores, meta)
    flags = scores > thr
    assert flags.sum() == 5                 # five isolated spikes allowed, the sixth is not
    assert thr == 5.0
    assert peak_false_alerts(merge_alerts(meta, flags)) == 5


def test_calibration_ignores_attack_windows():
    n = 12 * 360
    meta = windows(n, attack_at=range(100, 200))
    scores = np.zeros(n)
    scores[100:200] = 99                    # very high scores during the attack must not matter
    assert calibrate_threshold(scores, meta) == 0.0


def test_calibration_counts_merged_alerts_not_windows():
    # Six bursts of three adjacent windows each: six alerts, though 18 windows are flagged.
    n = 12 * 360
    meta = windows(n)
    scores = np.zeros(n)
    for k, i in enumerate([300, 900, 1500, 2100, 2700, 3300]):
        scores[i:i + 3] = 10 - k
    thr = calibrate_threshold(scores, meta)
    assert len(merge_alerts(meta, scores > thr)) == 5


def test_average_rule():
    n = 24 * 360                            # 24 hours: the average rule allows 10 alerts
    meta = windows(n)
    scores = np.zeros(n)
    for k, i in enumerate(range(100, n, 600)):
        scores[i] = 100 - k                 # 15 isolated spikes
    thr = calibrate_threshold(scores, meta, rule="average", normal_hours_total=24)
    assert (scores > thr).sum() == 10


def test_calibration_never_returns_an_almost_always_on_threshold():
    # Random scores over 24 h of normal operation. Flagging nearly every window
    # merges into one long alert per file, which a literal "lowest feasible
    # threshold" would accept. The downward scan must stop long before that.
    rng = np.random.default_rng(1)
    meta = windows(8640)
    scores = rng.gumbel(size=8640)
    thr = calibrate_threshold(scores, meta)
    flags = scores > thr
    assert flags.sum() < 100                            # a handful of alerts, not an always-on alarm
    assert peak_false_alerts(merge_alerts(meta, flags)) <= 5
    # One step lower breaks the budget, so the scan stopped at the right place.
    nxt = np.unique(scores)[np.unique(scores) < thr].max()
    assert peak_false_alerts(merge_alerts(meta, scores > nxt)) > 5