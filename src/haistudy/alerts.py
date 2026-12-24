"""Alerts: from window scores to alerts, false-alert counts, detected events and thresholds.

These rules are fixed by the pre-registration (doi:10.17605/OSF.IO/85GBC) and
are the same for every detector:

* A window is flagged when its anomaly score is strictly above the threshold.
  Scores must be oriented so that higher means more anomalous (for the
  isolation forest, use the negative mean path length).
* Within a file, flagged windows whose start times are less than 60 seconds
  apart belong to the same alert. An alert runs from the start of its first
  window to the end of its last, and is timed at the end of its first window.
* An alert is true if any of its windows overlaps a labelled attack, and false
  otherwise.
* An attack event is detected if at least one true alert overlaps it.
* Budget: no rolling 12-hour period within a file may contain more than five
  false alerts (the maximum rule). A file shorter than 12 hours is one period.
  The average rule (false alerts per 12 hours of normal operation) is kept as
  a sensitivity check and for acceptance criterion AC2.
* Calibration uses NORMAL validation windows only. The threshold is lowered
  from the top until the budget first breaks; the last threshold that kept
  the budget is used (deviation 1 in docs/deviation_log.md).

Every function works on a window table ``meta`` with the columns produced by
``windows.make_windows`` (``start``, ``end``, ``attack``) plus ``file``, and a
score array aligned with it row by row.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MERGE_GAP_S = 60
PERIOD_H = 12
BUDGET = 5


def _seconds(times) -> np.ndarray:
    """Timestamps as integer seconds, for fast arithmetic."""
    return pd.to_datetime(pd.Series(times)).to_numpy().astype("datetime64[s]").astype(np.int64)


def merge_alerts(meta: pd.DataFrame, flags: np.ndarray, merge_gap_s: int = MERGE_GAP_S) -> pd.DataFrame:
    """Merge flagged windows into alerts, file by file.

    Returns one row per alert with: file, time (end of its first window),
    start, end, n_windows, is_true (any window labelled attack).
    """
    flags = np.asarray(flags, dtype=bool)
    if len(flags) != len(meta):
        raise ValueError("flags and meta must have the same length")
    rows = []
    for name, part in meta.assign(_flag=flags).groupby("file", sort=False):
        part = part.sort_values("start")
        hit = part[part["_flag"]]
        if hit.empty:
            continue
        s = _seconds(hit["start"])
        new_alert = np.concatenate(([True], np.diff(s) >= merge_gap_s))
        group = np.cumsum(new_alert) - 1
        for g in range(group[-1] + 1):
            members = hit.iloc[np.flatnonzero(group == g)]
            rows.append({
                "file": name,
                "time": members["end"].iloc[0],
                "start": members["start"].iloc[0],
                "end": members["end"].iloc[-1],
                "n_windows": len(members),
                "is_true": bool(members["attack"].any()),
            })
    cols = ["file", "time", "start", "end", "n_windows", "is_true"]
    return pd.DataFrame(rows, columns=cols)


def peak_false_alerts(alerts: pd.DataFrame, period_h: float = PERIOD_H) -> int:
    """Largest number of false alerts in any rolling period within one file.

    A rolling period starts at any false alert. A file shorter than the period
    is covered by one period, which this calculation gives automatically.
    """
    false = alerts[~alerts["is_true"]]
    peak = 0
    p = int(period_h * 3600)
    for _, part in false.groupby("file"):
        t = np.sort(_seconds(part["time"]))
        counts = np.searchsorted(t, t + p, side="left") - np.arange(len(t))
        peak = max(peak, int(counts.max()))
    return peak


def average_false_alerts(alerts: pd.DataFrame, normal_hours: float, period_h: float = PERIOD_H) -> float:
    """False alerts per period of normal operation (the average rule, and AC2)."""
    if normal_hours <= 0:
        raise ValueError("normal_hours must be positive")
    return float((~alerts["is_true"]).sum()) / normal_hours * period_h


def normal_hours(df: pd.DataFrame) -> float:
    """Hours of normal (unlabelled) operation in one raw HAI file, at one row per second."""
    return float((df["attack"].to_numpy() == 0).sum()) / 3600.0


def attack_events(df: pd.DataFrame, file: str, merge_gap_s: int = MERGE_GAP_S) -> pd.DataFrame:
    """Labelled attack events in one raw HAI file.

    An event is a contiguous run of attack seconds. Runs separated by fewer
    than ``merge_gap_s`` unlabelled seconds are one event, as registered.
    """
    t = pd.to_datetime(df["time"]).reset_index(drop=True)
    a = df["attack"].to_numpy() > 0
    edges = np.flatnonzero(np.diff(np.concatenate(([0], a.astype(int), [0]))))
    starts, ends = edges[::2], edges[1::2] - 1
    if len(starts) > 1:
        unlabelled = _seconds(t.iloc[starts[1:]]) - _seconds(t.iloc[ends[:-1]]) - 1
        split = unlabelled >= merge_gap_s
        starts = starts[np.concatenate(([True], split))]
        ends = ends[np.concatenate((split, [True]))]
    return pd.DataFrame({
        "file": file,
        "event": np.arange(1, len(starts) + 1),
        "start": t.iloc[starts].to_numpy(),
        "end": t.iloc[ends].to_numpy(),
    })


def detected_events(events: pd.DataFrame, alerts: pd.DataFrame) -> pd.Series:
    """True for each event that at least one TRUE alert overlaps, aligned with ``events``."""
    true = alerts[alerts["is_true"]]
    out = np.zeros(len(events), dtype=bool)
    for i, ev in enumerate(events.itertuples(index=False)):
        same = true[true["file"] == ev.file]
        out[i] = bool(((same["start"] <= ev.end) & (same["end"] >= ev.start)).any())
    return pd.Series(out, index=events.index, name="detected")


def _alert_times(start_s: np.ndarray, end_s: np.ndarray, flags: np.ndarray, merge_gap_s: int) -> np.ndarray:
    """Alert times (end of first window) for one file, from sorted window starts. Numpy only."""
    idx = np.flatnonzero(flags)
    if len(idx) == 0:
        return idx
    first = np.concatenate(([True], np.diff(start_s[idx]) >= merge_gap_s))
    return end_s[idx[first]]


def _peak(times: np.ndarray, period_s: int) -> int:
    if len(times) == 0:
        return 0
    return int((np.searchsorted(times, times + period_s, side="left") - np.arange(len(times))).max())


def calibrate_threshold(scores, meta: pd.DataFrame, rule: str = "maximum", budget: int = BUDGET,
                        normal_hours_total: float | None = None, merge_gap_s: int = MERGE_GAP_S,
                        period_h: float = PERIOD_H) -> float:
    """Threshold calibrated to the false-alert budget on NORMAL windows.

    Only windows with attack == False are used, so every alert counted here is
    false. A window is flagged when its score is strictly above the threshold.
    The threshold starts at the highest normal score (nothing flagged) and is
    lowered through each distinct normal score in turn; the scan stops at the
    first threshold that breaks the budget, and the last threshold before it is
    returned. Stopping at the first break prevents a degenerate result: with
    alert merging, flagging nearly every window can collapse into a few long
    alerts and so appear to meet the budget (deviation 1, 14 December 2026).

    For rule="average", ``normal_hours_total`` must give the hours of normal
    operation that the normal windows come from.
    """
    if rule not in ("maximum", "average"):
        raise ValueError("rule must be 'maximum' or 'average'")
    if rule == "average" and not normal_hours_total:
        raise ValueError("rule='average' needs normal_hours_total")
    scores = np.asarray(scores, dtype=float)
    normal = ~meta["attack"].to_numpy()
    m = meta[normal].assign(_score=scores[normal])
    period_s = int(period_h * 3600)

    # Per file: start, end and score arrays sorted by start, built once.
    files = []
    for _, part in m.groupby("file", sort=False):
        part = part.sort_values("start")
        files.append((_seconds(part["start"]), _seconds(part["end"]), part["_score"].to_numpy()))

    all_scores = m["_score"].to_numpy()
    best = float(all_scores.max())
    for c in np.unique(all_scores)[::-1][1:]:      # descending, skipping the top (flags nothing)
        if rule == "maximum" and (all_scores > c).sum() <= budget:
            best = float(c)                          # at most `budget` flags, so at most `budget` alerts
            continue
        times = [_alert_times(st, en, sc > c, merge_gap_s) for st, en, sc in files]
        if rule == "maximum":
            ok = max(_peak(t, period_s) for t in times) <= budget
        else:
            ok = sum(len(t) for t in times) / normal_hours_total * period_h <= budget
        if not ok:
            break                                    # first break of the budget: stop here
        best = float(c)
    return best