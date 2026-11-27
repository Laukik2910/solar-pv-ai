"""Live decision pipeline - shared by Streamlit, scripts and (later) the FastAPI backend.

    raw window -> raw plausibility check -> derived + per-unit -> window features
               -> feature-range guard -> Isolation Forest -> classifier
               -> decision rule -> health score -> Prediction
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import resolve
from .features import prepare, window_features
from .health import health_score

RECOMMENDATIONS = {
    "Normal": "No action needed.",
    "Inverter": "Inspect inverter switching devices, gate drivers, cooling and connections.",
    "Sensor": "Check feedback-sensor wiring and calibration before acting on other alerts.",
    "Grid / electrical": "Check grid/load-side voltage quality and AC connections.",
    "PV array": "Inspect panels for shading, soiling, cracked cells or loose string connections.",
    "Controller": "Check MPPT / boost-converter controller settings and DC-link behaviour.",
    "Unknown": "Unusual behaviour that matches no known fault. Inspect the system and log the event.",
    "Data": "A reading is impossible or far outside anything seen before. Check that sensor and its connection.",
}


@dataclass
class Prediction:
    status: str                 # Normal | Fault | Unknown anomaly | Sensor / data problem
    label: str                  # human-readable condition
    group: str
    confidence: float           # classifier probability of the reported condition
    is_anomaly: bool
    anomaly_score: float        # 0..1 (0.5 = alarm threshold)
    probabilities: dict
    health: dict
    recommendation: str
    issues: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def anomaly01(raw_scores: np.ndarray, median: float, thr: float) -> np.ndarray:
    """Map IF anomaly score to 0..1 with 0.5 exactly at the decision threshold."""
    span = max(thr - median, 1e-9)
    return np.clip(0.5 * (raw_scores - median) / span, 0, 1)


class Predictor:
    """Load a trained bundle and score raw windows or precomputed feature rows."""

    def __init__(self, bundle: dict):
        self.b = bundle
        self.cfg = bundle["config"]
        self.features = bundle["feature_names"]
        self.classes = bundle["class_ids"]           # encoded index -> class id
        self.names = bundle["class_names"]
        self.groups = {k: v["group"] for k, v in self.cfg["classes"].items()}
        self.clf = bundle.get("clf", bundle["xgb"])
        self.main_name = bundle.get("main_classifier", "xgboost")
        self.ref = bundle.get("per_unit_ref")
        self.ranges = bundle.get("feature_range") or {
            c: (float(bundle["test_sample"][c].min()), float(bundle["test_sample"][c].max()))
            for c in self.features}
        self.window_size = self.cfg["features"]["window_size"]

    @classmethod
    def load(cls, feature_set: str = "full", models_dir: str | Path | None = None) -> "Predictor":
        models_dir = resolve(models_dir or "models")
        return cls(joblib.load(models_dir / feature_set / "bundle.joblib"))

    # ---------- guards ----------
    def check_validity(self, raw: pd.DataFrame) -> list[str]:
        """Physical plausibility of RAW readings (before any scaling)."""
        issues = []
        for sig, (lo, hi) in self.cfg["validity_ranges"].items():
            if sig in raw:
                v = raw[sig]
                if v.isna().any():
                    issues.append(f"{sig}: missing values")
                elif (v < lo).any() or (v > hi).any():
                    issues.append(f"{sig} = {v.mean():.4g} is physically implausible "
                                  f"(allowed {lo} to {hi})")
        return issues

    def check_feature_range(self, row: pd.Series) -> list[str]:
        """Reject inputs far outside the training data - tree models cannot extrapolate."""
        margin = self.cfg["decision"].get("out_of_range_margin", 0.5)
        issues = []
        for c in self.features:
            lo, hi = self.ranges[c]
            pad = margin * max(hi - lo, abs(hi) * 0.05, 1e-6)
            v = float(row[c])
            if not np.isfinite(v) or v < lo - pad or v > hi + pad:
                issues.append(f"{c} = {v:.4g} is outside the range seen in training "
                              f"[{lo:.4g}, {hi:.4g}]")
        return issues

    def _data_problem(self, issues: list[str]) -> Prediction:
        return Prediction(self.cfg["decision"]["sensor_label"], "Sensor / data problem", "Data",
                          0.0, True, 1.0, {}, {"score": 0.0, "band": "Critical", "components": {}},
                          RECOMMENDATIONS["Data"], issues)

    # ---------- scoring ----------
    def features_from_raw(self, raw: pd.DataFrame) -> pd.DataFrame:
        feats = window_features(prepare(raw, self.cfg, self.ref), self.cfg, self.b["feature_set"])
        if feats.empty:
            raise ValueError(f"Need at least {self.window_size} samples per window.")
        return feats

    def score_features(self, X: pd.DataFrame) -> list[Prediction]:
        X = X[self.features]
        a01 = anomaly01(-self.b["iforest"].score_samples(X), self.b["if_median"], self.b["if_threshold"])
        proba = self.clf.predict_proba(X)
        out = []
        for i in range(len(X)):
            issues = self.check_feature_range(X.iloc[i])
            out.append(self._data_problem(issues) if issues else self._decide(X.iloc[i], a01[i], proba[i]))
        return out

    def predict_window(self, raw: pd.DataFrame) -> Prediction:
        """raw: one window of raw samples (window_size rows, GPVS signal names)."""
        issues = self.check_validity(raw)
        if issues:
            return self._data_problem(issues)
        return self.score_features(self.features_from_raw(raw.iloc[: self.window_size]))[0]

    def _decide(self, row: pd.Series, a01: float, proba: np.ndarray) -> Prediction:
        dec = self.cfg["decision"]
        top = int(np.argmax(proba))
        cls_id, conf = self.classes[top], float(proba[top])
        p_normal = float(proba[self.classes.index(0)])
        is_anom = bool(a01 >= 0.5)
        probs = {self.names[c]: float(p) for c, p in zip(self.classes, proba)}

        if cls_id != 0 and conf >= dec["min_fault_confidence"]:
            status, label, group = "Fault", self.names[cls_id], self.groups[cls_id]
        elif is_anom:
            status = label = dec["unknown_label"]
            group, conf = "Unknown", 1 - p_normal
        else:
            status, label, group, conf = "Normal", "Normal", "Normal", p_normal
        health = health_score(row.to_dict(), a01, p_normal, self.b["normal_reference"], self.cfg)
        return Prediction(status, label, group, round(conf, 4), is_anom, round(float(a01), 4),
                          probs, health, RECOMMENDATIONS.get(group, ""))
