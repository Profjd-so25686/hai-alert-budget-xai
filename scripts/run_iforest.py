"""Tune the isolation forest on validation, then fit the chosen setting with all five seeds.

Steps, fixed by the pre-registration (and deviation log entry 4 for the seed):

  1. Load the cached windows and scale them with the training scaler, exactly
     as for PCA.
  2. For each setting (100 or 200 trees; 256 or 512 windows per tree), fit the
     forest on the training windows with the primary seed, score validation,
     calibrate the threshold to the alert budget and measure event recall.
  3. Select the setting with the highest event recall; ties go to the highest
     validation AUPRC.
  4. Fit the chosen setting with every seed, each with its own threshold. The
     primary seed is used for the confirmatory tests; the others show how far
     results depend on the seed.

Opens training and validation files only. The held-out files stay sealed.

Outputs:
  results/iforest_validation.json       every setting and seed, timings, versions
  results/iforest_seed<seed>.joblib     one fitted model and threshold per seed

Usage (from the project folder, environment active):

    python scripts/run_iforest.py
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import sklearn
import yaml

from run_pca import EXPECTED_VALIDATION_EVENTS, ROOT, git_commit  # also puts src/ on the path
from haistudy.data import DERIVED, TRAINING, VALIDATION, load_split
from haistudy.detectors import IsolationForestDetector
from haistudy.tuning import evaluate, select
from haistudy.windows import apply_scaler, fit_scaler


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "study.yaml").read_text(encoding="utf-8"))
    grid = cfg["detectors"]["isolation_forest"]
    seeds, primary = cfg["seeds"]["models"], cfg["seeds"]["primary"]
    t0 = time.time()

    print("Loading windows ...", flush=True)
    train = load_split(TRAINING)
    scaler = fit_scaler(train["features"])
    scaler.to_parquet(DERIVED / "scaler.parquet")
    X_train = apply_scaler(train["features"], scaler).to_numpy()
    val = load_split(VALIDATION)
    X_val = apply_scaler(val["features"], scaler).to_numpy()
    meta, events = val["meta"], val["events"]
    print(f"  {len(X_train):,} training windows; {len(X_val):,} validation windows "
          f"({int(meta['attack'].sum())} attack), {len(events)} attack events", flush=True)
    if len(events) != EXPECTED_VALIDATION_EVENTS:
        print(f"  NOTE: {len(events)} events found, {EXPECTED_VALIDATION_EVENTS} expected. "
              "Check before relying on recall.", flush=True)

    def run(trees: int, samples: int, seed: int):
        t = time.time()
        det = IsolationForestDetector(trees, samples, seed).fit(X_train)
        res = evaluate(det.score(X_val), meta, events, val["normal_hours"])
        row = {**det.settings(), "complexity": det.complexity, **res, "seconds": round(time.time() - t, 1)}
        print(f"  {trees} trees, {samples} samples, seed {seed}: recall "
              f"{res['events_detected']}/{res['events']} = {res['event_recall']:.2f} | "
              f"AUPRC {res['auprc']:.4f} | peak false alerts {res['peak_false_alerts_12h']} | "
              f"average {res['average_false_alerts_12h']:.2f} per 12 h | "
              f"threshold {res['threshold']:.4f} | {row['seconds']} s", flush=True)
        return det, row

    print(f"\nTuning on the primary seed ({primary}):", flush=True)
    fitted = [run(n, m, primary) for n in grid["n_estimators"] for m in grid["max_samples"]]
    best = select([row for _, row in fitted])
    print(f"\nChosen: {best['n_estimators']} trees, {best['max_samples']} samples per tree")

    print("\nChosen setting, all seeds:", flush=True)
    primary_model = next(det for det, row in fitted if row is best)
    by_seed = [(primary_model, best) if s == primary else run(best["n_estimators"], best["max_samples"], s)
               for s in seeds]
    detected = [row["events_detected"] for _, row in by_seed]
    print(f"  events detected across seeds {seeds}: {detected}")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    for det, row in by_seed:
        joblib.dump({"detector": det, "threshold": row["threshold"], "scaler_columns": list(scaler.columns)},
                    out / f"iforest_seed{row['seed']}.joblib")
    record = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "machine": platform.processor(),
        "training_windows": int(len(X_train)),
        "validation_windows": int(len(X_val)),
        "validation_attack_windows": int(meta["attack"].sum()),
        "validation_events": int(len(events)),
        "validation_normal_hours": val["normal_hours"],
        "selection_rule": cfg["detectors"]["selection"],
        "selection_seed": primary,
        "settings": [row for _, row in fitted],
        "chosen": {"n_estimators": best["n_estimators"], "max_samples": best["max_samples"]},
        "chosen_by_seed": [row for _, row in by_seed],
        "total_seconds": round(time.time() - t0, 1),
    }
    (out / "iforest_validation.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results/iforest_validation.json and {len(by_seed)} models ({record['total_seconds']} s in total)")


if __name__ == "__main__":
    main()
