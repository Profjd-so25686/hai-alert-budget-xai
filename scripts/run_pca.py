"""Tune the PCA baseline on validation and save the chosen model.

Steps, all fixed by the pre-registration:

  1. Window train1 to train3 and fit the scaler on their windows. The scaler
     is saved to data/derived/scaler.parquet and is shared by all three
     detectors.
  2. Window test1 and test2 (validation) and scale them with that scaler.
  3. For each variance setting (90, 95, 99 per cent): fit PCA on the training
     windows, score the validation windows, calibrate the threshold on the
     normal validation windows (maximum rule, five false alerts per rolling
     12 hours), and measure event recall.
  4. Select the setting with the highest event recall; ties go to the
     highest validation AUPRC. Save the model, its threshold and a results record.

Opens training and validation files only. The held-out files stay sealed:
data.py refuses them.

Outputs (results/ is not committed; copy the JSON into the log if needed):
  results/pca_validation.json   every setting, the choice, timings, versions
  results/pca_model.joblib      the chosen model and its threshold

Usage (from the project folder, environment active):

    python scripts/run_pca.py
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from haistudy.data import DERIVED, TRAINING, VALIDATION, load_split  # noqa: E402
from haistudy.detectors import PCADetector  # noqa: E402
from haistudy.tuning import evaluate, select  # noqa: E402
from haistudy.windows import apply_scaler, fit_scaler  # noqa: E402

EXPECTED_VALIDATION_EVENTS = 25


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "study.yaml").read_text(encoding="utf-8"))
    grid = cfg["detectors"]["pca"]["variance_retained"]
    t0 = time.time()

    print("Loading training windows (built once, then cached in data/derived) ...", flush=True)
    train = load_split(TRAINING)
    scaler = fit_scaler(train["features"])
    scaler.to_parquet(DERIVED / "scaler.parquet")
    X_train = apply_scaler(train["features"], scaler).to_numpy()
    print(f"  {len(X_train):,} training windows, {X_train.shape[1]} features", flush=True)

    print("Loading validation windows ...", flush=True)
    val = load_split(VALIDATION)
    X_val = apply_scaler(val["features"], scaler).to_numpy()
    meta, events = val["meta"], val["events"]
    n_attack = int(meta["attack"].sum())
    print(f"  {len(X_val):,} validation windows ({n_attack} attack), {len(events)} attack events, "
          f"{val['normal_hours']:.1f} h of normal operation", flush=True)
    if len(events) != EXPECTED_VALIDATION_EVENTS:
        print(f"  NOTE: {len(events)} events found, {EXPECTED_VALIDATION_EVENTS} expected. "
              "Check before relying on recall.", flush=True)

    rows, models = [], {}
    for v in grid:
        t = time.time()
        det = PCADetector(v).fit(X_train)
        scores = det.score(X_val)
        res = evaluate(scores, meta, events, val["normal_hours"])
        row = {**det.settings(), "complexity": det.complexity, **res, "seconds": round(time.time() - t, 1)}
        rows.append(row)
        models[v] = det
        print(f"  variance {v:.2f}: {det.n_components:>3} components | recall "
              f"{res['events_detected']}/{res['events']} = {res['event_recall']:.2f} | "
              f"AUPRC {res['auprc']:.4f} | "
              f"peak false alerts {res['peak_false_alerts_12h']} | "
              f"average {res['average_false_alerts_12h']:.2f} per 12 h | "
              f"threshold {res['threshold']:.4g} | {row['seconds']} s", flush=True)

    best = select(rows)
    chosen = models[best["variance_retained"]]
    print(f"\nChosen: variance {best['variance_retained']:.2f} ({best['n_components']} components), "
          f"event recall {best['event_recall']:.2f}, threshold {best['threshold']:.6g}")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    joblib.dump({"detector": chosen, "threshold": best["threshold"], "scaler_columns": list(scaler.columns)},
                out / "pca_model.joblib")
    record = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "machine": platform.processor(),
        "training_windows": int(len(X_train)),
        "validation_windows": int(len(X_val)),
        "validation_attack_windows": n_attack,
        "validation_events": int(len(events)),
        "validation_normal_hours": val["normal_hours"],
        "settings": rows,
        "chosen_variance_retained": best["variance_retained"],
        "selection_rule": cfg["detectors"]["selection"],
        "total_seconds": round(time.time() - t0, 1),
    }
    (out / "pca_validation.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results/pca_validation.json and results/pca_model.joblib ({record['total_seconds']} s in total)")


if __name__ == "__main__":
    main()