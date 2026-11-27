"""Ingestion engine: ESP32 samples -> per-device window buffer -> AI model -> DB, alerts, live push.

The same `Engine.ingest()` is called by the MQTT worker and by the HTTP telemetry endpoint,
so both transport paths behave identically.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import defaultdict
from datetime import timedelta

import numpy as np
import pandas as pd

from solarpv.inference import Predictor

from .db import Alert, Device, SessionLocal, WindowRecord, utcnow
from .settings import settings

log = logging.getLogger("solarpv.engine")

# ESP32 / JSON field names -> names used by the trained model (GPVS naming)
FIELD_ALIASES = {
    "vpv": "Vpv", "pv_voltage": "Vpv", "ipv": "Ipv", "pv_current": "Ipv", "vdc": "Vdc",
    "vac": "Vabc", "ac_voltage": "Vabc", "vabc": "Vabc",
    "iac": "Iabc", "ac_current": "Iabc", "iabc": "Iabc",
    "freq": "Vf", "frequency": "Vf", "f": "Vf", "vf": "Vf", "if": "If",
    "temp": "Temp", "temperature": "Temp", "t_panel": "Temp",
    "irr": "Irr", "irradiance": "Irr",
}
EXTRA_SIGNALS = ["Temp", "Irr"]   # stored and shown in the app; not used by the current model
# Plausibility of the extra sensors (e.g. DS18B20 returns -127 C when disconnected)
EXTRA_RANGES = {"Temp": (-40.0, 110.0), "Irr": (-50.0, 1600.0)}


def normalise_sample(raw: dict) -> dict:
    out = {}
    for k, v in raw.items():
        key = FIELD_ALIASES.get(str(k).strip().lower(), k)
        try:
            out[key] = float(v)
        except (TypeError, ValueError):
            continue
    if "Vf" in out and "If" not in out:
        out["If"] = out["Vf"]          # single-phase prototype: one frequency measurement
    return out


def extract_samples(payload: dict | list) -> list[dict]:
    """Accepts {"samples":[{...},...]} or a single reading {...} or a list of readings."""
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        items = payload["samples"]
    elif isinstance(payload, dict):
        items = [{k: v for k, v in payload.items() if k not in ("device_id", "ts", "seq")}]
    else:
        raise ValueError("Payload must be a JSON object or array.")
    return [normalise_sample(s) for s in items if isinstance(s, dict)]


class Hub:
    """Fan-out of live messages to WebSocket clients, safe to call from any thread."""

    def __init__(self):
        self.loop: asyncio.AbstractEventLoop | None = None
        self.subs: dict[str, set[asyncio.Queue]] = defaultdict(set)

    def subscribe(self, device_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self.subs[device_id].add(q)
        return q

    def unsubscribe(self, device_id: str, q: asyncio.Queue) -> None:
        self.subs[device_id].discard(q)

    def publish(self, device_id: str, msg: dict) -> None:
        if not self.loop:
            return
        for key in (device_id, "*"):
            for q in list(self.subs.get(key, ())):
                self.loop.call_soon_threadsafe(self._put, q, msg)

    @staticmethod
    def _put(q: asyncio.Queue, msg: dict) -> None:
        if q.full():
            q.get_nowait()          # drop oldest for slow clients
        q.put_nowait(msg)


class Engine:
    def __init__(self, predictor: Predictor, hub: Hub, status_publisher=None):
        self.pred = predictor
        self.hub = hub
        self.status_publisher = status_publisher   # e.g. MQTT publish back to the ESP32
        self.W = predictor.window_size
        self.required = [s for s in ("Vpv", "Ipv", "Vabc", "Iabc", "Vf")
                         if s in predictor.cfg["signals"]]
        self.buffers: dict[str, list[dict]] = defaultdict(list)
        self.streak: dict[str, int] = defaultdict(int)
        self.lock = threading.Lock()
        self._last_reading_push: dict[str, float] = {}

    # ------------------------------------------------------------ ingest
    def ingest(self, device_id: str, payload) -> dict:
        samples = extract_samples(payload)
        if not samples:
            return {"accepted": 0, "windows": []}
        last = samples[-1]
        live = self._live_view(last)
        with SessionLocal() as db:
            dev = db.get(Device, device_id) or Device(id=device_id, name=device_id)
            dev.last_seen = utcnow()
            dev.last_sample = live
            db.add(dev)
            db.commit()
        now = time.time()
        if now - self._last_reading_push.get(device_id, 0) > 0.5:      # max 2 pushes/s
            self._last_reading_push[device_id] = now
            self.hub.publish(device_id, {"type": "reading", "device_id": device_id, "data": live})

        windows = []
        with self.lock:
            buf = self.buffers[device_id]
            buf.extend(samples)
            while len(buf) >= self.W:
                chunk, self.buffers[device_id] = buf[: self.W], buf[self.W:]
                buf = self.buffers[device_id]
                windows.append(self._process(device_id, chunk))
        return {"accepted": len(samples), "buffered": len(self.buffers[device_id]),
                "window_size": self.W, "windows": windows}

    @staticmethod
    def _live_view(s: dict) -> dict:
        v = {k: s.get(k) for k in ("Vpv", "Ipv", "Vabc", "Iabc", "Vf", "Temp", "Irr") if k in s}
        if "Vpv" in s and "Ipv" in s:
            v["Ppv"] = s["Vpv"] * s["Ipv"]
        if "Vabc" in s and "Iabc" in s:
            v["Pac"] = s["Vabc"] * s["Iabc"]
        return v

    # ------------------------------------------------------------ one window
    def _process(self, device_id: str, chunk: list[dict]) -> dict:
        df = pd.DataFrame(chunk)
        missing = [s for s in self.required if s not in df or df[s].isna().all()]
        extra_bad = [f"{k} = {df[k].min():.4g}..{df[k].max():.4g} is physically implausible"
                     for k, (lo, hi) in EXTRA_RANGES.items()
                     if k in df and ((df[k] < lo) | (df[k] > hi)).any()]
        if missing:
            pred = self.pred._data_problem([f"missing signal(s) from device: {', '.join(missing)}"])
        elif extra_bad:
            pred = self.pred._data_problem(extra_bad)
        else:
            cols = [c for c in self.pred.cfg["signals"] if c in df]
            pred = self.pred.predict_window(df[cols].ffill().bfill())

        m = lambda c: float(df[c].mean()) if c in df and df[c].notna().any() else None
        ppv = float((df["Vpv"] * df["Ipv"]).mean()) if {"Vpv", "Ipv"} <= set(df) else None
        pac = float((df["Vabc"] * df["Iabc"]).mean()) if {"Vabc", "Iabc"} <= set(df) else None
        rec = WindowRecord(
            device_id=device_id, ts=utcnow(), n_samples=len(df),
            vpv=m("Vpv"), ipv=m("Ipv"), ppv=ppv, vac=m("Vabc"), iac=m("Iabc"), pac=pac,
            freq=m("Vf"), efficiency=(pac / ppv) if (ppv and pac is not None) else None, temp=m("Temp"), irradiance=m("Irr"),
            status=pred.status, label=pred.label, fault_group=pred.group, confidence=pred.confidence,
            anomaly_score=pred.anomaly_score, is_anomaly=pred.is_anomaly,
            health=pred.health.get("score"), health_band=pred.health.get("band"),
            probabilities=pred.probabilities, issues=pred.issues, recommendation=pred.recommendation)
        with SessionLocal() as db:
            db.add(rec)
            db.commit()
            alert = self._maybe_alert(db, device_id, rec)
        out = window_to_dict(rec)
        self.hub.publish(device_id, {"type": "window", "device_id": device_id, "data": out})
        if alert:
            self.hub.publish(device_id, {"type": "alert", "device_id": device_id, "data": alert_to_dict(alert)})
        if self.status_publisher:
            try:
                self.status_publisher(device_id, {"status": rec.status, "label": rec.label,
                                                  "health": rec.health, "band": rec.health_band})
            except Exception as e:  # never break ingestion because of the back-channel
                log.warning("status publish failed: %s", e)
        return out

    def _maybe_alert(self, db, device_id: str, rec: WindowRecord):
        if rec.status == "Normal":
            self.streak[device_id] = 0
            return None
        self.streak[device_id] += 1
        if self.streak[device_id] < settings.alert_confirm_windows:
            return None
        since = utcnow() - timedelta(seconds=settings.alert_cooldown_s)
        recent = (db.query(Alert).filter(Alert.device_id == device_id, Alert.label == rec.label,
                                         Alert.ts >= since).first())
        if recent:
            return None
        if rec.status == "Fault":
            sev = "critical" if (rec.health or 0) < 40 else "warning"
            msg = f"{rec.label} detected with {rec.confidence:.0%} confidence."
        elif rec.status == "Sensor / data problem":
            sev, msg = "info", "Sensor or data problem: " + "; ".join(rec.issues or [])
        else:
            sev, msg = "warning", "Unusual behaviour that does not match a known fault."
        a = Alert(device_id=device_id, severity=sev, status=rec.status, label=rec.label, message=msg,
                  recommendation=rec.recommendation, confidence=rec.confidence, health=rec.health)
        db.add(a)
        db.commit()
        return a


# ------------------------------------------------------------ serialisers
def _iso(dt):
    return dt.isoformat() if dt else None


def window_to_dict(r: WindowRecord) -> dict:
    rnd = lambda x, n=3: None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(x, n)
    return {
        "id": r.id, "ts": _iso(r.ts), "n_samples": r.n_samples,
        "readings": {"vpv": rnd(r.vpv), "ipv": rnd(r.ipv), "ppv": rnd(r.ppv, 2), "vac": rnd(r.vac),
                     "iac": rnd(r.iac), "pac": rnd(r.pac, 2), "freq": rnd(r.freq), "efficiency": rnd(r.efficiency),
                     "temp": rnd(r.temp, 2), "irradiance": rnd(r.irradiance, 1)},
        "prediction": {"status": r.status, "label": r.label, "group": r.fault_group,
                       "confidence": r.confidence, "anomaly_score": r.anomaly_score, "is_anomaly": r.is_anomaly,
                       "probabilities": r.probabilities, "issues": r.issues, "recommendation": r.recommendation},
        "health": {"score": r.health, "band": r.health_band},
    }


def alert_to_dict(a: Alert) -> dict:
    return {"id": a.id, "device_id": a.device_id, "ts": _iso(a.ts), "severity": a.severity, "status": a.status,
            "label": a.label, "message": a.message, "recommendation": a.recommendation,
            "confidence": a.confidence, "health": a.health, "acknowledged": a.acknowledged}
