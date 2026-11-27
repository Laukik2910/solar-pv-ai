"""Application-level 0-100 health score.

This is OUR index, not an industry standard. Every component is in [0, 1] where 1 = good:
    normal_behaviour   1 - Isolation Forest anomaly score (0.5 = on the alarm threshold)
    p_normal           classifier probability that the window is Normal
    efficiency         closeness of the efficiency proxy to its Normal reference
    ac_stability       closeness of AC voltage / current / frequency spread to Normal
    health = 100 * weighted mean of the components (weights in config.yaml)
"""
from __future__ import annotations

import numpy as np

COMPONENTS = ("normal_behaviour", "p_normal", "efficiency", "ac_stability")


def _closeness(value: float, ref_mean: float, ref_std: float, tol: float = 4.0) -> float:
    """1 at the Normal mean, falling linearly to 0 at `tol` Normal std-devs away."""
    if ref_std is None or not np.isfinite(ref_std) or ref_std <= 0:
        ref_std = abs(ref_mean) * 0.05 + 1e-6
    z = abs(value - ref_mean) / ref_std
    return float(np.clip(1 - z / tol, 0, 1))


def health_score(feat_row: dict, anomaly01: float, p_normal: float, ref: dict, cfg: dict) -> dict:
    w = cfg["health"]["weights"]
    terms = {
        "normal_behaviour": float(np.clip(1 - anomaly01, 0, 1)),
        "p_normal": float(np.clip(p_normal, 0, 1)),
    }
    if "Eff_proxy_mean" in feat_row and "Eff_proxy_mean" in ref:
        terms["efficiency"] = _closeness(feat_row["Eff_proxy_mean"], *ref["Eff_proxy_mean"])
    else:
        terms["efficiency"] = terms["p_normal"]
    stab = [_closeness(feat_row[k], *ref[k]) for k in ("Vabc_std", "Vf_std", "Iabc_std")
            if k in feat_row and k in ref]
    terms["ac_stability"] = float(np.mean(stab)) if stab else terms["normal_behaviour"]
    weights = {"normal_behaviour": w["anomaly"], "p_normal": w["fault_probability"],
               "efficiency": w["efficiency"], "ac_stability": w["stability"]}
    score = 100 * sum(weights[k] * terms[k] for k in COMPONENTS) / sum(weights.values())
    return {"score": round(score, 1), "band": band(score, cfg), "components": terms}


def band(score: float, cfg: dict) -> str:
    for lower in sorted(cfg["health"]["bands"], reverse=True):
        if score >= lower:
            return cfg["health"]["bands"][lower]
    return "Critical"
