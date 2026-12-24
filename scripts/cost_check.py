"""Final cost check: does explaining the tuned detectors fit the 24 CPU-hour limit?

The registered rule: KernelSHAP uses 100 background windows and 2,838 samples,
unless the tuned detectors would need more than 24 CPU hours. In that case the
fallback, 50 background windows and 2,838 samples, is used for ALL detectors.

How it is measured (deviation log entry 10):

  * all 11 tuned models are timed: PCA, and five seeds each of the isolation
    forest and the autoencoder;
  * each explains the same 10 validation windows, 4 attack and 6 normal;
  * everything runs on one thread, and the larger of wall-clock and CPU time
    is used;
  * total = mean seconds per window, summed over models, x 1,638 windows.

The first complete run decides. The script refuses to overwrite its result, so
that the check cannot be repeated until it gives a preferred answer.

It times explanations only; it does not report what they say. Opens training
and validation files only. The held-out files stay sealed.

Output:  results/cost_check.json

Usage (from the project folder, environment active; close other programs):

    python scripts/cost_check.py
"""
from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import shap
import sklearn
import torch
import yaml
from threadpoolctl import threadpool_limits

from run_pca import ROOT, git_commit  # also puts src/ on the path
from haistudy.data import TRAINING, VALIDATION, load_split
from haistudy.explain import background_sample, mean_path_length, projected_hours
from haistudy.windows import apply_scaler, fit_scaler

WINDOWS_PER_RUN = 1638        # pilot note P5: 1,000 normal and about 638 attack windows
N_ATTACK, N_NORMAL = 4, 6
CHUNK = 50_000                # rows per model call, to keep memory bounded


def load_models(seeds) -> list[tuple[str, object]]:
    """The 11 tuned models as (label, function to explain), each limited to one thread."""
    results, out = ROOT / "results", []
    files = ["pca_model"] + [f"iforest_seed{s}" for s in seeds] + [f"autoencoder_seed{s}" for s in seeds]
    missing = [f for f in files if not (results / f"{f}.joblib").exists()]
    if missing:
        sys.exit(f"Missing tuned models: {', '.join(missing)}. Run the tuning scripts first.")
    for name in files:
        det = joblib.load(results / f"{name}.joblib")["detector"]
        if det.name == "isolation_forest":
            det.forest.n_jobs = 1
            out.append((name, lambda Z, d=det: mean_path_length(d.forest, Z)))
        else:
            out.append((name, det.score))
    return out


def time_model(f, background: np.ndarray, Xe: np.ndarray, nsamples: int, l1_reg) -> tuple[float, float]:
    """Seconds per window (larger of wall and CPU) and the additivity gap."""
    def g(Z):
        return np.concatenate([f(Z[i:i + CHUNK]) for i in range(0, len(Z), CHUNK)])
    np.random.seed(0)                        # KernelSHAP draws from numpy's global generator
    explainer = shap.KernelExplainer(g, background)
    w, c = time.perf_counter(), time.process_time()
    sv = np.asarray(explainer.shap_values(Xe, nsamples=nsamples, l1_reg=l1_reg, silent=True))
    seconds = max(time.perf_counter() - w, time.process_time() - c) / len(Xe)
    target = g(Xe)
    gap = np.abs(sv.sum(axis=1) + float(np.ravel(explainer.expected_value)[0]) - target).max()
    return seconds, float(gap / max(1.0, np.abs(target).max()))


def main() -> None:
    out = ROOT / "results" / "cost_check.json"
    if out.exists():
        sys.exit("results/cost_check.json already exists. The first complete run decides (log entry 10).")
    cfg = yaml.safe_load((ROOT / "config" / "study.yaml").read_text(encoding="utf-8"))
    ex, seeds = cfg["explanation"], cfg["seeds"]
    limit = float(ex["cpu_hour_limit"])
    settings = {"proposed": (ex["background_windows"], ex["kernelshap_nsamples"]),
                "fallback": (ex["fallback"]["background_windows"], ex["fallback"]["kernelshap_nsamples"])}
    torch.set_num_threads(1)
    models = load_models(seeds["models"])

    print("Loading windows ...", flush=True)
    train = load_split(TRAINING)
    scaler = fit_scaler(train["features"])
    X_train = apply_scaler(train["features"], scaler).to_numpy()
    val = load_split(VALIDATION)
    X_val = apply_scaler(val["features"], scaler).to_numpy()
    attack = val["meta"]["attack"].to_numpy(dtype=bool)
    rng = np.random.default_rng(seeds["normal_window_sample"])
    Xe = X_val[np.concatenate([rng.choice(np.flatnonzero(attack), N_ATTACK, replace=False),
                               rng.choice(np.flatnonzero(~attack), N_NORMAL, replace=False)])]
    print(f"  {len(models)} tuned models, {len(Xe)} validation windows each, one thread", flush=True)

    rows, totals = [], {}
    with threadpool_limits(limits=1):
        for label, (size, nsamples) in settings.items():
            background = background_sample(X_train, size, seeds["background_sample"])
            print(f"\n{label.capitalize()}: {size} background windows, {nsamples:,} samples", flush=True)
            for name, f in models:
                secs, gap = time_model(f, background, Xe, nsamples, ex["kernelshap_l1_reg"])
                rows.append({"setting": label, "model": name, "seconds_per_window": round(secs, 3),
                             "relative_additivity_gap": gap,
                             "hours": round(projected_hours([secs], WINDOWS_PER_RUN), 3)})
                print(f"  {name:<20} {secs:6.2f} s per window | {rows[-1]['hours']:5.2f} CPU h", flush=True)
            totals[label] = projected_hours(
                [r["seconds_per_window"] for r in rows if r["setting"] == label], WINDOWS_PER_RUN)
            print(f"  total {totals[label]:.1f} CPU h (limit {limit:.0f})", flush=True)

    decision = "proposed" if totals["proposed"] <= limit else "fallback"
    print(f"\nDecision: use the {decision} setting for all detectors, {settings[decision][0]} background windows.")
    if totals[decision] > limit:
        print("  WARNING: the fallback also exceeds the limit. Stop here; the plan does not cover this case.")
    out.write_text(json.dumps({
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "python": platform.python_version(), "numpy": np.__version__, "scikit_learn": sklearn.__version__,
        "torch": torch.__version__, "shap": shap.__version__, "machine": platform.processor(),
        "threads": 1, "windows_timed": len(Xe), "windows_per_run": WINDOWS_PER_RUN,
        "limit_cpu_hours": limit, "totals_cpu_hours": {k: round(v, 2) for k, v in totals.items()},
        "decision": decision, "background_windows": settings[decision][0],
        "kernelshap_nsamples": settings[decision][1], "models": rows,
    }, indent=2) + "\n", encoding="utf-8")
    print("Saved results/cost_check.json")


if __name__ == "__main__":
    main()
