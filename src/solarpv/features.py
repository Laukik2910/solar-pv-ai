"""Feature engineering: derived signals + per-window statistical signatures.

One "window" = window_size consecutive samples (200 = one 50 Hz cycle at GPVS rate).
Each window becomes one row of features, e.g. Vpv_mean, Vpv_std, Vpv_min, Vpv_max, Vpv_delta.
The SAME function is used for training and live inference, so preprocessing never drifts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6


def add_derived(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    for name, expr in cfg["features"]["derived"].items():
        try:
            df[name] = df.eval(expr)
        except Exception:
            continue  # inputs not available (e.g. partial hardware frame)
    if "Eff_proxy" in df:
        # efficiency proxy is only meaningful when there is DC power
        df["Eff_proxy"] = (
            df["Eff_proxy"].replace([np.inf, -np.inf], np.nan).clip(-10, 10).fillna(0.0)
        )
    return df


def per_unit_reference(normal_raw: pd.DataFrame, cfg: dict) -> dict[str, float]:
    """RMS of every signal during normal operation -> the '1.0 per-unit' value.

    RMS works for DC signals (= their level) and AC waveforms (= their effective value).
    Only the training part of the Normal file should be passed in (no test leakage).
    """
    df = add_derived(normal_raw, cfg)
    sigs = list(cfg["signals"]) + list(cfg["features"]["derived"].keys())
    ref = {}
    for s in sigs:
        if s in df:
            r = float(np.sqrt(np.mean(np.square(df[s].to_numpy(dtype=float)))))
            ref[s] = r if r > EPS else 1.0
    return ref


def apply_per_unit(df: pd.DataFrame, ref: dict | None) -> pd.DataFrame:
    if not ref:
        return df
    df = df.copy()
    for s, r in ref.items():
        if s in df:
            df[s] = df[s] / r
    return df


def prepare(raw: pd.DataFrame, cfg: dict, ref: dict | None) -> pd.DataFrame:
    """raw samples -> derived signals -> per-unit. Used by BOTH training and inference."""
    return apply_per_unit(add_derived(raw, cfg), ref if cfg["features"].get("per_unit") else None)


def signals_for_set(cfg: dict, feature_set: str) -> list[str]:
    if feature_set == "full":
        return list(cfg["signals"]) + list(cfg["features"]["derived"].keys())
    if feature_set == "hardware":
        return list(cfg["features"]["hardware_signals"])
    raise ValueError(f"Unknown feature set '{feature_set}'")


def feature_names(cfg: dict, feature_set: str) -> list[str]:
    stats = list(cfg["features"]["stats"]) + (["delta"] if cfg["features"]["add_delta"] else [])
    return [f"{s}_{st}" for s in signals_for_set(cfg, feature_set) for st in stats]


def window_features(df: pd.DataFrame, cfg: dict, feature_set: str) -> pd.DataFrame:
    """df: raw samples (already with derived signals). Returns one row per window."""
    sigs = signals_for_set(cfg, feature_set)
    size = cfg["features"]["window_size"]
    step = cfg["features"]["window_step"]
    arr = df[sigs].to_numpy(dtype=np.float64)
    n = (len(arr) - size) // step + 1
    if n <= 0:
        return pd.DataFrame(columns=feature_names(cfg, feature_set))
    idx = np.arange(size)[None, :] + step * np.arange(n)[:, None]
    w = arr[idx]                                   # (n_windows, size, n_signals)
    parts = {}
    for st in cfg["features"]["stats"]:
        parts[st] = getattr(np, st)(w, axis=1)
    if cfg["features"]["add_delta"]:
        parts["delta"] = w[:, -1, :] - w[:, 0, :]
    cols, data = [], []
    for j, s in enumerate(sigs):
        for st, v in parts.items():
            cols.append(f"{s}_{st}")
            data.append(v[:, j])
    return pd.DataFrame(np.column_stack(data), columns=cols)


def build_window_table(dataset: dict[int, pd.DataFrame], cfg: dict, feature_set: str,
                       ref: dict | None = None) -> pd.DataFrame:
    """Windows for every class with label + time-ordered split (train/val/test)."""
    sp = cfg["split"]
    tables = []
    for cls, raw in dataset.items():
        raw = prepare(raw, cfg, ref)
        segments = [g for _, g in raw.groupby("_segment")] if "_segment" in raw else [raw]
        for seg in segments:
            for lab, part in seg.groupby("label", sort=False):
                feats = window_features(part.reset_index(drop=True), cfg, feature_set)
                if feats.empty:
                    continue
                n = len(feats)
                a, b = int(n * sp["train"]), int(n * (sp["train"] + sp["val"]))
                split = np.array(["train"] * a + ["val"] * (b - a) + ["test"] * (n - b))
                feats["label"] = int(lab)
                feats["split"] = split
                feats["source_file"] = cls
                feats["window_idx"] = np.arange(n)
                tables.append(feats)
    return pd.concat(tables, ignore_index=True)
