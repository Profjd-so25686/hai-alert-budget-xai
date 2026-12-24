"""Data: loading HAI files under the fixed partition, and caching their windows.

The partition is fixed by the pre-registration:

    training     train1, train2, train3   (normal operation only)
    validation   test1, test2             (tuning and calibration)
    held out     test3, test4, test5      (sealed; opened once, in week 20)

Every loader here refuses a held-out file unless ``allow_held_out=True`` is
passed, so the sealed files cannot be opened by accident while detectors are
being built and tuned. Lift the guard only in the final evaluation script,
after the files have been verified against docs/hai_manifest.json.

Windowing a file takes a while, so ``load_file`` keeps, for each file, its
windows, its attack events and its hours of normal operation in
data/derived/. That folder is excluded from the repository by .gitignore,
like the raw data.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .alerts import attack_events, normal_hours
from .windows import fill_short_gaps, make_windows

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "hai-21.03"
DERIVED = ROOT / "data" / "derived"

TRAINING = ("train1", "train2", "train3")
VALIDATION = ("test1", "test2")
HELD_OUT = ("test3", "test4", "test5")


def _check(name: str, allow_held_out: bool) -> None:
    if name in HELD_OUT and not allow_held_out:
        raise PermissionError(f"{name} is a sealed held-out file. It may be opened only in the final "
                              "evaluation, with allow_held_out=True, after manifest verification.")
    if name not in TRAINING + VALIDATION + HELD_OUT:
        raise ValueError(f"unknown HAI file: {name}")


def read_raw(name: str, allow_held_out: bool = False, raw: Path = RAW) -> pd.DataFrame:
    """One raw HAI file, as pandas reads it."""
    _check(name, allow_held_out)
    return pd.read_csv(Path(raw) / f"{name}.csv.gz")


def load_file(name: str, allow_held_out: bool = False, raw: Path = RAW, derived: Path = DERIVED,
              rebuild: bool = False) -> dict:
    """Windows, attack events and normal hours for one file, built once and then read from the cache.

    Returns a dict with:
      features      one row per window, 395 columns in the study
      meta          file, start, end, attack (aligned with features row by row)
      events        one row per labelled attack event (empty for training files)
      normal_hours  hours of normal operation in the raw file
      gaps          short gaps filled, long gaps left, and windows dropped because of them
    """
    _check(name, allow_held_out)
    derived = Path(derived)
    win_path = derived / f"{name}.windows.parquet"
    ev_path = derived / f"{name}.events.parquet"
    info_path = derived / f"{name}.info.json"

    cached = win_path.exists() and ev_path.exists() and info_path.exists()
    if cached:                       # a cache written before the gap rule existed is rebuilt once
        cached = "gaps" in json.loads(info_path.read_text(encoding="utf-8"))
    if rebuild or not cached:
        df, gaps = fill_short_gaps(read_raw(name, allow_held_out, raw))
        features, meta = make_windows(df)
        events = attack_events(df, name) if "attack" in df.columns else attack_events(df.assign(attack=0), name)
        span = pd.to_datetime(df["time"].iloc[[0, -1]])
        seconds = int((span.iloc[1] - span.iloc[0]).total_seconds()) + 1
        gaps["windows_dropped"] = max(0, (seconds - 60) // 10 + 1) - len(features)
        info = {"file": name, "gaps": gaps, "rows": len(df), "windows": len(features),
                "normal_hours": normal_hours(df) if "attack" in df.columns else len(df) / 3600.0}
        derived.mkdir(parents=True, exist_ok=True)
        pd.concat([meta, features], axis=1).to_parquet(win_path, index=False)
        events.to_parquet(ev_path, index=False)
        info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    table = pd.read_parquet(win_path)
    meta = table[["start", "end", "attack"]].assign(file=name)[["file", "start", "end", "attack"]]
    features = table.drop(columns=["start", "end", "attack"])
    info = json.loads(info_path.read_text(encoding="utf-8"))
    return {"features": features, "meta": meta, "events": pd.read_parquet(ev_path),
            "normal_hours": float(info["normal_hours"]), "gaps": info["gaps"]}


def load_split(names, allow_held_out: bool = False, **kwargs) -> dict:
    """Several files stacked in the order given, with the same keys as ``load_file``."""
    parts = [load_file(n, allow_held_out, **kwargs) for n in names]
    return {
        "features": pd.concat([p["features"] for p in parts], ignore_index=True),
        "meta": pd.concat([p["meta"] for p in parts], ignore_index=True),
        "events": pd.concat([p["events"] for p in parts], ignore_index=True),
        "normal_hours": float(np.sum([p["normal_hours"] for p in parts])),
        "gaps": dict(zip(names, (p["gaps"] for p in parts))),
    }