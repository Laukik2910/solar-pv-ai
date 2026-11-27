"""Smoke tests: python -m pytest tests   (uses the synthetic sample data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from solarpv.config import load_config  # noqa: E402
from solarpv.data import label_file, make_synthetic_gpvs, normalise_columns  # noqa: E402
from solarpv.features import add_derived, feature_names, window_features  # noqa: E402
from solarpv.inference import Predictor  # noqa: E402
from solarpv.training import train_feature_set  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_column_aliases():
    df = pd.DataFrame(columns=["Time", "IPV", "vpv", "|Iabc|", "fV"])
    assert list(normalise_columns(df).columns) == ["Time", "Ipv", "Vpv", "Iabc", "Vf"]


def test_window_shapes(cfg):
    df = pd.DataFrame(np.random.rand(1000, len(cfg["signals"])), columns=cfg["signals"])
    for fs in ("full", "hardware"):
        f = window_features(add_derived(df, cfg), cfg, fs)
        assert len(f) == 1000 // cfg["features"]["window_size"]
        assert list(f.columns) == feature_names(cfg, fs)


def test_label_modes(cfg):
    df = pd.DataFrame(np.random.rand(1000, 2), columns=["a", "b"])
    for mode, expect_normal in [("drop_pre_fault", 0), ("whole_file", 0), ("relabel_normal", 1)]:
        cfg2 = {**cfg, "data": {**cfg["data"], "label_mode": mode}}
        out = label_file(df, 3, cfg2)
        assert (out.label == 0).any() == bool(expect_normal)


def test_train_and_predict(cfg, tmp_path):
    make_synthetic_gpvs(tmp_path, rows=20_000)
    from solarpv.data import load_dataset
    ds = load_dataset(cfg, tmp_path)
    b = train_feature_set(ds, cfg, "hardware", "test")
    p = Predictor(b)
    raw = pd.read_csv(tmp_path / "F0M.csv").iloc[:cfg["features"]["window_size"]]
    r = p.predict_window(raw)
    assert r.status in {"Normal", "Fault", cfg["decision"]["unknown_label"]}
    assert 0 <= r.health["score"] <= 100
    bad = raw.copy(); bad["Vf"] = 999
    assert p.predict_window(bad).status == cfg["decision"]["sensor_label"]


def test_guard_and_processed_match(cfg, tmp_path):
    from solarpv.data import load_dataset
    from solarpv.training import make_table
    make_synthetic_gpvs(tmp_path, rows=20_000)
    ds = load_dataset(cfg, tmp_path)
    b_raw = train_feature_set(ds, cfg, "hardware", "raw")
    table, ref = make_table(ds, cfg, "hardware")
    b_proc = train_feature_set(None, cfg, "hardware", "processed", table=table, ref=ref)
    assert b_raw["metrics"]["xgboost"]["accuracy"] == b_proc["metrics"]["xgboost"]["accuracy"]
    p = Predictor(b_raw)
    row = b_raw["test_sample"][b_raw["feature_names"]].iloc[[0]].copy()
    row.iloc[0, 0] = 1e6
    assert p.score_features(row)[0].status == cfg["decision"]["sensor_label"]
