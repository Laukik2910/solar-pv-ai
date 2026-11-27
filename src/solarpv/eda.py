"""Exploratory data analysis helpers (pure data - plotting happens in the app / report script).

Everything here works in PHYSICAL units (volts, amps, ...), not per-unit, so the plots are
readable in a report. Used by the Streamlit "EDA" page and scripts/eda_report.py.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .config import class_names
from .data import label_file, read_gpvs_file
from .features import build_window_table

# Signals shown by default (physical meaning in brackets)
KEY_SIGNALS = ["Vpv", "Ipv", "Ppv", "Vdc", "Vabc", "Iabc", "Vf", "Eff_proxy"]
UNITS = {"Vpv": "V", "Ipv": "A", "Ppv": "W", "Vdc": "V", "Vabc": "V", "Iabc": "A",
         "Vf": "Hz", "If": "Hz", "Pac_proxy": "W", "Eff_proxy": "ratio"}


def load_unlabelled(cfg: dict, data_dir: Path) -> dict[int, pd.DataFrame]:
    """Full raw files, no onset handling - for looking at what happens AT the fault onset."""
    out = {}
    for idx in cfg["classes"]:
        p = data_dir / cfg["data"]["file_pattern"].format(idx=idx)
        if p.exists():
            out[idx] = read_gpvs_file(p, cfg["signals"])
    return out


def dataset_summary(raw: dict[int, pd.DataFrame], cfg: dict) -> pd.DataFrame:
    names = class_names(cfg)
    rows = []
    for idx, df in raw.items():
        used = label_file(df, idx, cfg)
        rows.append({
            "File": cfg["data"]["file_pattern"].format(idx=idx), "Class": names[idx],
            "Raw rows": len(df), "Rows used": int((used.label == idx).sum()),
            "Windows": int((used.label == idx).sum()) // cfg["features"]["window_size"],
            "Missing values": int(df.isna().sum().sum()),
        })
    return pd.DataFrame(rows)


def window_table_physical(labelled: dict[int, pd.DataFrame], cfg: dict,
                          feature_set: str = "full") -> pd.DataFrame:
    """Window features in physical units (per-unit scaling switched off)."""
    c = copy.deepcopy(cfg)
    c["features"]["per_unit"] = False
    t = build_window_table(labelled, c, feature_set, ref=None)
    names = class_names(cfg)
    t["class"] = t.label.map(lambda k: f"F{k} {names[k]}")
    return t


def class_profile(table: pd.DataFrame, signals=KEY_SIGNALS) -> pd.DataFrame:
    """Mean of each signal per class, plus % change vs Normal (the 'fault signature' table)."""
    cols = [f"{s}_mean" for s in signals if f"{s}_mean" in table]
    prof = table.groupby("class")[cols].mean()
    normal = prof.loc[[i for i in prof.index if i.startswith("F0")][0]]
    change = (prof - normal) / normal.abs().replace(0, np.nan) * 100
    prof.columns = [c.replace("_mean", "") for c in prof.columns]
    change.columns = [c.replace("_mean", "") + " Δ%" for c in change.columns]
    return pd.concat([prof, change], axis=1)


def correlation(table: pd.DataFrame, signals=KEY_SIGNALS, stat: str = "mean",
                only_normal: bool = False) -> pd.DataFrame:
    t = table[table.label == 0] if only_normal else table
    cols = [f"{s}_{stat}" for s in signals if f"{s}_{stat}" in t]
    return t[cols].corr()


def pca_2d(table: pd.DataFrame, feature_cols: list[str], max_points: int = 4000,
           seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    t = table.sample(min(len(table), max_points), random_state=seed)
    X = StandardScaler().fit_transform(t[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0))
    pca = PCA(n_components=2, random_state=seed)
    xy = pca.fit_transform(X)
    return pd.DataFrame({"PC1": xy[:, 0], "PC2": xy[:, 1], "class": t["class"].values}), \
        pca.explained_variance_ratio_


def separability(table: pd.DataFrame, feature_cols: list[str], top: int = 15) -> pd.Series:
    """Fisher-style score per feature: between-class variance / within-class variance.
    High = that single feature already separates the classes well."""
    g = table.groupby("label")[feature_cols]
    between = g.mean().var()
    within = g.var().mean().replace(0, np.nan)
    return (between / within).dropna().sort_values(ascending=False).head(top)


def onset_segment(raw: pd.DataFrame, cfg: dict, span_fraction: float = 0.06) -> tuple[pd.DataFrame, int]:
    """Samples around the nominal fault onset (to show the change in the raw signal)."""
    n = len(raw)
    onset = int(n * cfg["data"]["fault_onset_fraction"])
    half = int(n * span_fraction / 2)
    lo, hi = max(onset - half, 0), min(onset + half, n)
    return raw.iloc[lo:hi], onset
