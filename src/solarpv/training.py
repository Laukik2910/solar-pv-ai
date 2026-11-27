"""Train Isolation Forest + XGBoost + Random Forest for one feature set.

Training can start from RAW samples (recommended - guarantees that training and live
inference use identical feature code) or from a PROCESSED window table (faster reruns).
"""
from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .config import class_names, resolve
from .features import build_window_table, feature_names, per_unit_reference

log = logging.getLogger(__name__)
META_COLS = ["label", "split", "source_file", "window_idx"]


# ------------------------------------------------------------------ helpers
def compute_reference(dataset: dict, cfg: dict) -> dict | None:
    """Per-unit reference from the TRAINING part of the Normal file only."""
    if not cfg["features"].get("per_unit"):
        return None
    normal = dataset[0]
    normal = normal[normal.label == 0]
    return per_unit_reference(normal.iloc[: int(len(normal) * cfg["split"]["train"])], cfg)


def ensure_split(table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add a time-ordered train/val/test split per class if the table has none."""
    if "split" in table:
        return table
    sp, parts = cfg["split"], []
    for _, g in table.groupby("label", sort=False):
        n = len(g)
        a, b = int(n * sp["train"]), int(n * (sp["train"] + sp["val"]))
        g = g.copy()
        g["split"] = ["train"] * a + ["val"] * (b - a) + ["test"] * (n - b)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def make_table(dataset: dict, cfg: dict, feature_set: str) -> tuple[pd.DataFrame, dict | None]:
    ref = compute_reference(dataset, cfg)
    return build_window_table(dataset, cfg, feature_set, ref), ref


def _clf_metrics(y_true, y_pred, labels, names) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro",
                                                 zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f),
        "per_class": classification_report(y_true, y_pred, labels=labels,
                                           target_names=[names[l] for l in labels],
                                           output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


class _EncodedRF:
    """Wrap RF so predict_proba columns follow the same class order as XGBoost."""

    def __init__(self, rf, class_ids):
        self.rf, self.class_ids = rf, class_ids
        self.feature_importances_ = rf.feature_importances_

    def predict_proba(self, X):
        p = self.rf.predict_proba(X)
        out = np.zeros((len(X), len(self.class_ids)))
        for j, c in enumerate(self.rf.classes_):
            out[:, self.class_ids.index(c)] = p[:, j]
        return out


# ------------------------------------------------------------------ training
def train_feature_set(dataset: dict | None, cfg: dict, feature_set: str, data_source: str,
                      table: pd.DataFrame | None = None, ref: dict | None = None) -> dict:
    """Pass `dataset` (raw) OR `table` (processed windows, + its per-unit `ref`)."""
    t0 = time.time()
    names = class_names(cfg)
    if table is None:
        table, ref = make_table(dataset, cfg, feature_set)
        feats = feature_names(cfg, feature_set)
    else:
        table = ensure_split(table, cfg)
        feats = [c for c in table.columns if c not in META_COLS]
    tr, va, te = (table[table.split == s] for s in ("train", "val", "test"))
    class_ids = sorted(int(c) for c in table.label.unique())
    enc = {c: i for i, c in enumerate(class_ids)}
    log.info("[%s] windows: train=%d val=%d test=%d, %d features, classes=%s",
             feature_set, len(tr), len(va), len(te), len(feats), class_ids)

    m = cfg["models"]
    rs = m["random_state"]
    sw = compute_sample_weight("balanced", tr.label) if m.get("balance_classes") else None

    # ---- Isolation Forest: NORMAL windows only ----
    iforest = IsolationForest(n_estimators=m["isolation_forest"]["n_estimators"],
                              random_state=rs, n_jobs=-1)
    iforest.fit(tr.loc[tr.label == 0, feats])
    a_val_norm = -iforest.score_samples(va.loc[va.label == 0, feats])
    thr = float(np.percentile(a_val_norm, 100 - m["isolation_forest"]["threshold_percentile"]))
    med = float(np.median(a_val_norm))

    # ---- XGBoost ----
    xp = dict(m["xgboost"])
    es = xp.pop("early_stopping_rounds", None)
    xgb = XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", random_state=rs,
                        n_jobs=-1, early_stopping_rounds=es, **xp)
    xgb.fit(tr[feats], tr.label.map(enc), sample_weight=sw,
            eval_set=[(va[feats], va.label.map(enc))], verbose=False)

    # ---- Random Forest ----
    rf = RandomForestClassifier(n_estimators=m["random_forest"]["n_estimators"], random_state=rs,
                                n_jobs=-1, class_weight="balanced" if m.get("balance_classes") else None)
    rf.fit(tr[feats], tr.label)
    rf_enc = _EncodedRF(rf, class_ids)

    # ---- choose the live classifier on VALIDATION data (never on test) ----
    val_f1 = {
        "xgboost": f1_score(va.label, [class_ids[i] for i in xgb.predict(va[feats])], average="macro"),
        "random_forest": f1_score(va.label, rf.predict(va[feats]), average="macro"),
    }
    choice = m.get("main_classifier", "auto")
    main = max(val_f1, key=val_f1.get) if choice == "auto" else choice
    clf = xgb if main == "xgboost" else rf_enc
    log.info("[%s] validation macro-F1 %s -> main classifier: %s", feature_set,
             {k: round(v, 4) for k, v in val_f1.items()}, main)

    norm = tr.loc[tr.label == 0, feats]
    fit_part = table.loc[table.split != "test", feats]
    bundle = {
        "feature_set": feature_set, "feature_names": feats, "class_ids": class_ids,
        "class_names": names, "iforest": iforest, "if_threshold": thr, "if_median": med,
        "xgb": xgb, "rf": rf_enc, "clf": clf, "main_classifier": main,
        "per_unit_ref": ref,
        "normal_reference": {c: (float(norm[c].mean()), float(norm[c].std())) for c in feats},
        "feature_range": {c: (float(fit_part[c].min()), float(fit_part[c].max())) for c in feats},
        "config": cfg, "data_source": data_source,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # ---- evaluation on held-out TEST windows ----
    from .inference import Predictor, anomaly01  # local import avoids a cycle
    y = te.label.to_numpy()
    preds = {
        "xgboost": np.array([class_ids[i] for i in xgb.predict(te[feats])]),
        "random_forest": rf.predict(te[feats]),
    }
    a01 = anomaly01(-iforest.score_samples(te[feats]), med, thr)
    flag, is_fault = a01 >= 0.5, y != 0
    tp, fp = int((flag & is_fault).sum()), int((flag & ~is_fault).sum())
    fn, tn = int((~flag & is_fault).sum()), int((~flag & ~is_fault).sum())

    sys_out = Predictor(bundle).score_features(te[feats])
    truth = [names[c] for c in y]
    metrics = {
        "feature_set": feature_set, "data_source": data_source,
        "main_classifier": main, "validation_macro_f1": val_f1,
        "per_unit": ref is not None,
        "n_windows": {"train": len(tr), "val": len(va), "test": len(te)},
        "n_features": len(feats),
        "xgboost": _clf_metrics(y, preds["xgboost"], class_ids, names),
        "random_forest": _clf_metrics(y, preds["random_forest"], class_ids, names),
        "isolation_forest": {
            "threshold": thr, "fault_recall": tp / max(tp + fn, 1),
            "false_alarm_rate": fp / max(fp + tn, 1), "precision": tp / max(tp + fp, 1),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "per_class_flag_rate": {names[c]: float(flag[y == c].mean()) for c in class_ids},
        },
        "system": {
            "exact_match_accuracy": float(np.mean([p.label == t for p, t in zip(sys_out, truth)])),
            "unknown_rate": float(np.mean([p.status == cfg["decision"]["unknown_label"] for p in sys_out])),
            "data_problem_rate": float(np.mean([p.status == cfg["decision"]["sensor_label"] for p in sys_out])),
            "missed_fault_rate": float(np.mean([p.status == "Normal"
                                                for p, t in zip(sys_out, y) if t != 0]))
            if is_fault.any() else 0.0,
        },
        "class_ids": class_ids, "class_names": [names[c] for c in class_ids],
        "training_seconds": round(time.time() - t0, 1),
    }
    bundle["metrics"] = metrics
    bundle["test_sample"] = pd.concat(
        [g.sample(min(len(g), 250), random_state=rs) for _, g in te.groupby("label")]
    )[feats + ["label"]].reset_index(drop=True)
    return bundle


# ------------------------------------------------------------------ saving
def save_bundle(bundle: dict, cfg: dict) -> Path:
    out = resolve(cfg["paths"]["models_dir"]) / bundle["feature_set"]
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out / "bundle.joblib", compress=3)          # used by the app / pipeline
    for name in ("xgb", "iforest"):                                  # individual pickles
        with open(out / f"{name}.pkl", "wb") as f:
            pickle.dump(bundle[name], f)
    with open(out / "rf.pkl", "wb") as f:
        pickle.dump(bundle["rf"].rf, f)
    bundle["xgb"].save_model(out / "xgb_model.json")                # version-safe XGBoost format
    with open(out / "metrics.json", "w") as f:
        json.dump(bundle["metrics"], f, indent=2)
    if bundle.get("per_unit_ref"):
        with open(out / "per_unit_reference.json", "w") as f:
            json.dump(bundle["per_unit_ref"], f, indent=2)
    imp = pd.Series(bundle["clf"].feature_importances_, index=bundle["feature_names"])
    imp.sort_values(ascending=False).to_csv(out / "feature_importance.csv", header=["importance"])
    _save_shap(bundle, out)
    return out


def _save_shap(bundle: dict, out: Path) -> None:
    """Optional SHAP plot for XGBoost. Never fails training."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap
    except Exception as e:  # not installed, or broken dependency (e.g. cv2 / numpy mismatch)
        log.info("SHAP unavailable (%s) - skipping SHAP plot.", e)
        return
    try:
        X = bundle["test_sample"][bundle["feature_names"]]
        sv = shap.TreeExplainer(bundle["xgb"]).shap_values(X)
        if isinstance(sv, np.ndarray) and sv.ndim == 3:   # newer shap: (n, features, classes)
            sv = [sv[:, :, k] for k in range(sv.shape[2])]
        shap.summary_plot(sv, X, show=False, max_display=15, plot_type="bar",
                          class_names=[bundle["class_names"][c] for c in bundle["class_ids"]])
        plt.tight_layout()
        plt.savefig(out / "shap_summary.png", dpi=130)
        plt.close()
    except Exception as e:
        log.warning("SHAP plot failed: %s", e)
