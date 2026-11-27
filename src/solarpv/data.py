"""Loading GPVS-Faults CSV files and labelling them.

GPVS columns (Mendeley, Bakdi et al. 2020):
    Time, Ipv, Vpv, Vdc, ia, ib, ic, va, vb, vc, Iabc, If, Vabc, Vf
Column names vary slightly between copies, so names are normalised through ALIASES.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import resolve

log = logging.getLogger(__name__)

# lower-cased variant -> canonical name
ALIASES = {
    "time": "Time", "t": "Time",
    "ipv": "Ipv", "vpv": "Vpv", "vdc": "Vdc",
    "ia": "ia", "ib": "ib", "ic": "ic",
    "va": "va", "vb": "vb", "vc": "vc",
    "iabc": "Iabc", "|iabc|": "Iabc",
    "vabc": "Vabc", "|vabc|": "Vabc",
    "if": "If", "fi": "If", "f_i": "If",
    "vf": "Vf", "fv": "Vf", "f_v": "Vf",
}


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    for c in df.columns:
        key = str(c).strip().lower().replace(" ", "")
        if key in ALIASES:
            mapping[c] = ALIASES[key]
    return df.rename(columns=mapping)


def read_gpvs_file(path: Path, signals: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = normalise_columns(df)
    missing = [s for s in signals if s not in df.columns]
    if missing:
        raise ValueError(
            f"{path.name}: missing columns {missing}. Found {list(df.columns)}. "
            "Add the variant spelling to ALIASES in src/solarpv/data.py."
        )
    df = df[signals].apply(pd.to_numeric, errors="coerce")
    return df.dropna().reset_index(drop=True)


def label_file(df: pd.DataFrame, file_idx: int, cfg: dict) -> pd.DataFrame:
    """Attach `label` and `segment` columns according to data.label_mode."""
    d = cfg["data"]
    n = len(df)
    df = df.copy()
    df["label"] = file_idx
    if file_idx == 0 or d["label_mode"] == "whole_file":
        return df
    onset = int(n * d["fault_onset_fraction"])
    guard = int(n * d["onset_guard_fraction"])
    pre = df.iloc[: max(onset - guard, 0)].copy()
    post = df.iloc[onset + guard:].copy()
    if d["label_mode"] == "drop_pre_fault":
        return post.reset_index(drop=True)
    if d["label_mode"] == "relabel_normal":
        pre["label"] = 0
        # keep them as separate contiguous segments so windows never straddle the gap
        pre["_segment"] = 0
        post["_segment"] = 1
        return pd.concat([pre, post], ignore_index=True)
    raise ValueError(f"Unknown label_mode: {d['label_mode']}")


def find_data_dir(cfg: dict, prefer: str = "raw") -> Path:
    """Use real data if present, otherwise fall back to the synthetic sample."""
    raw = resolve(cfg["data"]["raw_dir"])
    sample = resolve(cfg["data"]["sample_dir"])
    first = cfg["data"]["file_pattern"].format(idx=0)
    if prefer == "raw" and (raw / first).exists():
        return raw
    if (sample / first).exists():
        if prefer == "raw":
            log.warning("Real GPVS data not found in %s -> using SYNTHETIC sample data.", raw)
        return sample
    raise FileNotFoundError(
        f"No data found. Put GPVS CSVs in {raw} or run: python scripts/make_sample_data.py"
    )


def load_dataset(cfg: dict, data_dir: Path | None = None) -> dict[int, pd.DataFrame]:
    """Returns {class_id: labelled raw dataframe} for every class file found."""
    data_dir = data_dir or find_data_dir(cfg)
    out = {}
    for idx in cfg["classes"]:
        path = data_dir / cfg["data"]["file_pattern"].format(idx=idx)
        if not path.exists():
            log.warning("Missing %s - class %d skipped.", path.name, idx)
            continue
        raw = read_gpvs_file(path, cfg["signals"])
        out[idx] = label_file(raw, idx, cfg)
        log.info("Loaded %s: %d rows", path.name, len(out[idx]))
    if 0 not in out:
        raise RuntimeError("The Normal file (F0) is required.")
    return out


def is_synthetic(data_dir: Path) -> bool:
    return (data_dir / "SYNTHETIC").exists()


# ---------------------------------------------------------------------------
# Synthetic GPVS-shaped generator (for testing the pipeline without real data).
# Signatures are loosely inspired by the fault descriptions; NOT physically exact.
# ---------------------------------------------------------------------------
def make_synthetic_gpvs(out_dir: Path, rows: int = 60_000, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    fs, f0 = 10_000.0, 50.0  # 200 samples per 50 Hz cycle
    t = np.arange(rows) / fs
    for idx in range(8):
        irr = 1 + 0.02 * np.sin(2 * np.pi * t / t[-1])  # slow insolation drift
        vpv = 85 + rng.normal(0, 0.4, rows)
        ipv = 2.4 * irr + rng.normal(0, 0.05, rows)
        vdc = 148 + rng.normal(0, 0.6, rows)
        amp_i, amp_v, freq = 0.66 * irr, 100.0, f0
        phase_err = np.zeros(3)
        onset = rows // 2
        m = np.zeros(rows, bool)
        m[onset:] = True
        if idx == 1:   # inverter (IGBT) fault: one phase current collapses
            phase_err = np.array([0, 0, 1.0])
        if idx == 2:   # feedback sensor fault: bias on one phase voltage reading
            pass
        if idx == 4:   # partial shading: lower Ipv, slight Vpv change
            ipv[m] *= 0.65; vpv[m] -= 5
        if idx == 5:   # 15% open circuit: small Ipv loss
            ipv[m] *= 0.80
        if idx == 6:   # controller gain fault: oscillating Vdc / Vpv
            vdc[m] += 6 * np.sin(2 * np.pi * 7 * t[m]); vpv[m] += 2 * np.sin(2 * np.pi * 7 * t[m])
        if idx == 7:   # controller time-constant fault: slow ripple
            vdc[m] += 4 * np.sin(2 * np.pi * 2 * t[m]); ipv[m] += 0.15 * np.sin(2 * np.pi * 2 * t[m])
        cols = {}
        for k, ph in enumerate([0, -2 * np.pi / 3, 2 * np.pi / 3]):
            ai = amp_i * (1 - phase_err[k] * m * 0.9)
            av = np.full(rows, amp_v)
            if idx == 3:  # fluctuating, distorted grid voltage after onset
                av = np.where(m, amp_v * (0.9 + 0.1 * np.sin(2 * np.pi * 3 * t)), amp_v)
            cols["i" + "abc"[k]] = ai * np.sin(2 * np.pi * freq * t + ph) + rng.normal(0, 0.01, rows)
            v = av * np.sin(2 * np.pi * freq * t + ph) + rng.normal(0, 0.5, rows)
            if idx == 3:
                v = np.where(m, v + 8 * np.sin(2 * np.pi * 5 * freq * t + ph), v)
            if idx == 2 and k == 1:
                v = np.where(m, v * 1.15 + 5, v)
            cols["v" + "abc"[k]] = v
        iabc = np.sqrt((cols["ia"] ** 2 + cols["ib"] ** 2 + cols["ic"] ** 2) * 2 / 3)
        vabc = np.sqrt((cols["va"] ** 2 + cols["vb"] ** 2 + cols["vc"] ** 2) * 2 / 3)
        df = pd.DataFrame({
            "Time": t, "Ipv": ipv, "Vpv": vpv, "Vdc": vdc, **cols,
            "Iabc": iabc, "If": f0 + rng.normal(0, 0.02, rows),
            "Vabc": vabc, "Vf": f0 + rng.normal(0, 0.02, rows),
        })
        df.to_csv(out_dir / f"F{idx}M.csv", index=False)
    (out_dir / "SYNTHETIC").write_text("These files are synthetic test data, not GPVS.\n")
