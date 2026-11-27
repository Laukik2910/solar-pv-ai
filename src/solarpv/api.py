"""Backend stub for the next phase (ESP32 -> MQTT/HTTP -> this API -> Flutter app).

Not used by the Streamlit demo. To try it:
    pip install fastapi uvicorn
    uvicorn solarpv.api:app --app-dir src --reload
POST /predict with {"model": "hardware", "samples": [{"Vpv": .., "Ipv": .., ...}, ...]}
(exactly window_size samples, using the signal names in config.yaml).
"""
from __future__ import annotations

import pandas as pd

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
except ImportError as e:  # pragma: no cover
    raise ImportError("Install fastapi + uvicorn to use the API: pip install fastapi uvicorn") from e

from .inference import Predictor

app = FastAPI(title="Solar PV AI")
_predictors: dict[str, Predictor] = {}


class WindowIn(BaseModel):
    model: str = "hardware"
    samples: list[dict[str, float]]


def _get(model: str) -> Predictor:
    if model not in _predictors:
        _predictors[model] = Predictor.load(model)
    return _predictors[model]


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/predict")
def predict(w: WindowIn):
    pred = _get(w.model)
    need = pred.cfg["features"]["window_size"]
    if len(w.samples) < need:
        raise HTTPException(400, f"Need {need} samples, got {len(w.samples)}")
    return pred.predict_window(pd.DataFrame(w.samples[:need])).to_dict()
