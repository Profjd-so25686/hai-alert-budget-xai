"""Tune the autoencoder on validation, then fit the chosen setting with all five seeds.

Steps, fixed by the pre-registration (deviation log entries 4 and 7 cover the
selection seed and the training details the plan left open):

  1. Load the cached windows and scale them with the training scaler, exactly
     as for PCA and the isolation forest.
  2. For each setting (bottleneck 8, 16 or 32; one or two hidden layers), train
     on the training windows with the primary seed. Training stops early on the
     normal validation windows. Then score validation, calibrate the threshold
     to the alert budget and measure event recall.
  3. Select the setting with the highest event recall; ties go to the highest
     validation AUPRC.
  4. Fit the chosen setting with every seed, each with its own threshold.

Opens training and validation files only. The held-out files stay sealed.

Outputs:
  results/autoencoder_validation.json       every setting and seed, timings, versions
  results/autoencoder_seed<seed>.joblib     one fitted model and threshold per seed

Usage (from the project folder, environment active):

    python scripts/run_autoencoder.py
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import sklearn
import torch
import yaml

from run_pca import EXPECTED_VALIDATION_EVENTS, ROOT, git_commit  # also puts src/ on the path
from haistudy.autoencoder import AutoencoderDetector
from haistudy.data import DERIVED, TRAINING, VALIDATION, load_split
from haistudy.tuning import evaluate, select
from haistudy.windows import apply_scaler, fit_scaler


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "study.yaml").read_text(encoding="utf-8"))
    grid = cfg["detectors"]["autoencoder"]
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
    X_stop = X_val[~meta["attack"].to_numpy(dtype=bool)]      # normal validation windows only
    print(f"  {len(X_train):,} training windows; {len(X_val):,} validation windows "
          f"({int(meta['attack'].sum())} attack), {len(events)} attack events", flush=True)
    for name, g in {**train["gaps"], **val["gaps"]}.items():
        print(f"  {name}: {g['short_gaps_filled']} short gaps filled, {g['long_gaps']} long gaps, "
              f"{g['windows_dropped']} windows dropped", flush=True)
    if len(events) != EXPECTED_VALIDATION_EVENTS:
        print(f"  NOTE: {len(events)} events found, {EXPECTED_VALIDATION_EVENTS} expected. "
              "Check before relying on recall.", flush=True)

    def run(bottleneck: int, layers: int, seed: int):
        t = time.time()
        det = AutoencoderDetector(bottleneck, layers, seed, hidden_width=grid["hidden_width"],
                                  learning_rate=grid["learning_rate"], patience=grid["early_stopping_patience"],
                                  max_epochs=grid["max_epochs"]).fit(X_train, X_stop)
        res = evaluate(det.score(X_val), meta, events, val["normal_hours"])
        row = {**det.settings(), "complexity": det.complexity, **res, "seconds": round(time.time() - t, 1)}
        print(f"  bottleneck {bottleneck}, {layers} hidden, seed {seed}: recall "
              f"{res['events_detected']}/{res['events']} = {res['event_recall']:.2f} | "
              f"AUPRC {res['auprc']:.4f} | peak false alerts {res['peak_false_alerts_12h']} | "
              f"average {res['average_false_alerts_12h']:.2f} per 12 h | "
              f"threshold {res['threshold']:.4g} | best epoch {det.best_epoch} of {len(det.history)} | {row['seconds']} s", flush=True)
        return det, row

    print(f"\nTuning on the primary seed ({primary}):", flush=True)
    fitted = [run(n, m, primary) for n in grid["bottleneck"] for m in grid["hidden_layers"]]
    best = select([row for _, row in fitted])
    print(f"\nChosen: bottleneck {best['bottleneck']}, {best['hidden_layers']} hidden layer(s)")

    print("\nChosen setting, all seeds:", flush=True)
    primary_model = next(det for det, row in fitted if row is best)
    by_seed = [(primary_model, best) if s == primary else run(best["bottleneck"], best["hidden_layers"], s)
               for s in seeds]
    detected = [row["events_detected"] for _, row in by_seed]
    print(f"  events detected across seeds {seeds}: {detected}")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    for det, row in by_seed:
        joblib.dump({"detector": det, "threshold": row["threshold"], "scaler_columns": list(scaler.columns)},
                    out / f"autoencoder_seed{row['seed']}.joblib")
    record = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "machine": platform.processor(),
        "training_windows": int(len(X_train)),
        "validation_windows": int(len(X_val)),
        "validation_attack_windows": int(meta["attack"].sum()),
        "validation_events": int(len(events)),
        "validation_normal_hours": val["normal_hours"],
        "gaps": {**train["gaps"], **val["gaps"]},
        "selection_rule": cfg["detectors"]["selection"],
        "selection_seed": primary,
        "settings": [row for _, row in fitted],
        "chosen": {"bottleneck": best["bottleneck"], "hidden_layers": best["hidden_layers"]},
        "chosen_by_seed": [row for _, row in by_seed],
        "total_seconds": round(time.time() - t0, 1),
    }
    (out / "autoencoder_validation.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results/autoencoder_validation.json and {len(by_seed)} models ({record['total_seconds']} s in total)")


if __name__ == "__main__":
    main()
