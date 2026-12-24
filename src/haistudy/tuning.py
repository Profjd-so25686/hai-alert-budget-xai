"""Tuning: evaluate one detector setting at the alert budget, and pick the best setting.

The same two functions serve all three detectors:

``evaluate`` takes validation scores, calibrates the threshold on the normal
validation windows (maximum rule, budget of five false alerts in any rolling
12 hours), then reports event recall and false alerts at that threshold. The
average false-alert rate at the same threshold is reported alongside, for the
registered sensitivity check.

``select`` applies the registered selection rule: highest validation event
recall at the alert budget, ties broken by validation AUPRC. A tie on both
goes to the simpler model (not registered; needed only to make the rule total).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .alerts import (
    average_false_alerts,
    calibrate_threshold,
    detected_events,
    merge_alerts,
    peak_false_alerts,
)


def window_auprc(scores, meta: pd.DataFrame) -> float:
    """Area under the precision-recall curve over windows, with no point adjustment.

    Uses the window labels directly, so it does not depend on any threshold.
    Computed as average precision. NaN if no window is labelled attack.
    """
    labels = meta["attack"].to_numpy(dtype=bool)
    return float(average_precision_score(labels, np.asarray(scores, dtype=float))) if labels.any() else float("nan")


def evaluate(scores, meta: pd.DataFrame, events: pd.DataFrame, normal_hours_total: float) -> dict:
    """Calibrate on normal windows, then measure recall and false alerts on the same files."""
    scores = np.asarray(scores, dtype=float)
    threshold = calibrate_threshold(scores, meta, rule="maximum")
    alerts = merge_alerts(meta, scores > threshold)
    detected = detected_events(events, alerts)
    return {
        "threshold": threshold,
        "events": int(len(events)),
        "events_detected": int(detected.sum()),
        "event_recall": float(detected.mean()) if len(events) else float("nan"),
        "auprc": window_auprc(scores, meta),
        "alerts": int(len(alerts)),
        "true_alerts": int(alerts["is_true"].sum()),
        "false_alerts": int((~alerts["is_true"]).sum()),
        "peak_false_alerts_12h": peak_false_alerts(alerts),
        "average_false_alerts_12h": average_false_alerts(alerts, normal_hours_total),
        "flagged_windows": int((scores > threshold).sum()),
        "detected_event_ids": [f"{f}:{e}" for f, e, d in
                               zip(events["file"], events["event"], detected) if d],
    }


def select(rows: list[dict]) -> dict:
    """Highest event recall; ties go to the highest AUPRC, then the smallest ``complexity``.

    Each row needs ``events_detected``, ``auprc`` and ``complexity``. Recall is compared
    as a count of detected events (every setting is scored on the same
    events), so floating-point noise cannot split a tie.
    """
    if not rows:
        raise ValueError("nothing to select from")
    return min(rows, key=lambda r: (-r["events_detected"], -r["auprc"], r["complexity"]))