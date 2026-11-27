"""Solar PV AI backend.

    uvicorn app.main:app --host 0.0.0.0 --port 8000        (run from the backend/ folder)

Interactive API docs: http://localhost:8000/docs
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import timedelta

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import func

from solarpv.inference import Predictor

from .db import Alert, Device, SessionLocal, WindowRecord, init_db, utcnow
from .engine import Engine, Hub, alert_to_dict, window_to_dict
from .mqtt_worker import MqttBridge
from .settings import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("solarpv.api")
STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    predictor = Predictor.load(settings.model_set, settings.models_dir)
    if settings.model_set != "hardware":
        log.warning("MODEL_SET=%s needs signals the ESP32 does not measure; use 'hardware'.", settings.model_set)
    hub = Hub()
    hub.loop = asyncio.get_running_loop()
    bridge = MqttBridge() if settings.mqtt_enabled else None
    engine = Engine(predictor, hub, bridge.publish_status if bridge else None)
    if bridge:
        bridge.start(engine)
    STATE.update(predictor=predictor, hub=hub, engine=engine, bridge=bridge)
    log.info("Model '%s' loaded (window = %d samples, classifier = %s)",
             settings.model_set, predictor.window_size, predictor.main_name)
    yield
    if bridge:
        bridge.stop()


app = FastAPI(title="Solar PV AI backend", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------------ auth
def app_auth(x_api_key: str = Header(default="")):
    if settings.app_api_key and x_api_key != settings.app_api_key:
        raise HTTPException(401, "Invalid or missing X-API-Key")


def device_auth(x_device_key: str = Header(default="")):
    if settings.device_api_key and x_device_key != settings.device_api_key:
        raise HTTPException(401, "Invalid or missing X-Device-Key")


def online(dev: Device) -> bool:
    if not dev.last_seen:
        return False
    ls = dev.last_seen if dev.last_seen.tzinfo else dev.last_seen.replace(tzinfo=utcnow().tzinfo)
    return (utcnow() - ls).total_seconds() < settings.online_timeout_s


def device_dict(d: Device) -> dict:
    return {"id": d.id, "name": d.name, "location": d.location, "online": online(d),
            "last_seen": d.last_seen.isoformat() if d.last_seen else None}


def get_device(db, device_id: str) -> Device:
    d = db.get(Device, device_id)
    if not d:
        raise HTTPException(404, f"Unknown device '{device_id}'")
    return d


# ------------------------------------------------------------------ system
@app.get("/health", tags=["system"])
def health():
    b = STATE.get("bridge")
    return {"ok": True, "model_loaded": "predictor" in STATE,
            "mqtt": {"enabled": settings.mqtt_enabled, "connected": bool(b and b.connected)}}


@app.get("/api/v1/model", tags=["system"], dependencies=[Depends(app_auth)])
def model_info():
    p: Predictor = STATE["predictor"]
    m = p.b.get("metrics", {})
    return {"feature_set": p.b["feature_set"], "classifier": p.main_name, "window_size": p.window_size,
            "trained_at": p.b.get("trained_at"), "data_source": p.b.get("data_source"),
            "classes": [p.names[c] for c in p.classes], "required_signals": STATE["engine"].required,
            "test_metrics": {"accuracy": m.get(p.main_name, {}).get("accuracy"),
                             "macro_f1": m.get(p.main_name, {}).get("macro_f1"),
                             "missed_fault_rate": m.get("system", {}).get("missed_fault_rate")}}


# ------------------------------------------------------------------ ingestion (ESP32 over HTTP)
@app.post("/api/v1/devices/{device_id}/telemetry", tags=["ingestion"], dependencies=[Depends(device_auth)])
async def telemetry(device_id: str, request: Request):
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(400, "Body must be JSON")
    try:
        return await asyncio.to_thread(STATE["engine"].ingest, device_id, payload)
    except ValueError as e:
        raise HTTPException(400, str(e))


# ------------------------------------------------------------------ app endpoints
class DeviceUpdate(BaseModel):
    name: str | None = None
    location: str | None = None


@app.get("/api/v1/devices", tags=["devices"], dependencies=[Depends(app_auth)])
def list_devices():
    with SessionLocal() as db:
        out = []
        for d in db.query(Device).order_by(Device.id).all():
            last = db.query(WindowRecord).filter_by(device_id=d.id).order_by(WindowRecord.id.desc()).first()
            out.append({**device_dict(d), "status": last.status if last else None,
                        "label": last.label if last else None, "health": last.health if last else None,
                        "health_band": last.health_band if last else None})
        return out


@app.patch("/api/v1/devices/{device_id}", tags=["devices"], dependencies=[Depends(app_auth)])
def update_device(device_id: str, body: DeviceUpdate):
    with SessionLocal() as db:
        d = get_device(db, device_id)
        if body.name is not None:
            d.name = body.name
        if body.location is not None:
            d.location = body.location
        db.commit()
        return device_dict(d)


@app.get("/api/v1/devices/{device_id}/status", tags=["devices"], dependencies=[Depends(app_auth)])
def device_status(device_id: str):
    """Everything the home screen needs in one call."""
    eng: Engine = STATE["engine"]
    with SessionLocal() as db:
        d = get_device(db, device_id)
        last = db.query(WindowRecord).filter_by(device_id=device_id).order_by(WindowRecord.id.desc()).first()
        day = utcnow() - timedelta(hours=24)
        q = db.query(WindowRecord).filter(WindowRecord.device_id == device_id, WindowRecord.ts >= day)
        total = q.count()
        normal = q.filter(WindowRecord.status == "Normal").count()
        open_alerts = db.query(Alert).filter_by(device_id=device_id, acknowledged=False).count()
        return {"device": device_dict(d), "live": d.last_sample,
                "latest": window_to_dict(last) if last else None,
                "buffer": {"buffered": len(eng.buffers.get(device_id, [])), "window_size": eng.W},
                "last_24h": {"windows": total, "normal_share": (normal / total) if total else None},
                "open_alerts": open_alerts}


@app.get("/api/v1/devices/{device_id}/history", tags=["devices"], dependencies=[Depends(app_auth)])
def history(device_id: str, minutes: int = Query(60, ge=1, le=60 * 24 * 90),
            max_points: int = Query(300, ge=10, le=5000)):
    """Analysed windows in the time range (oldest first), evenly thinned to max_points."""
    with SessionLocal() as db:
        get_device(db, device_id)
        rows = (db.query(WindowRecord)
                .filter(WindowRecord.device_id == device_id,
                        WindowRecord.ts >= utcnow() - timedelta(minutes=minutes))
                .order_by(WindowRecord.id.asc()).all())
    if len(rows) > max_points:
        idx = np.linspace(0, len(rows) - 1, max_points).astype(int)
        rows = [rows[i] for i in idx]
    return [window_to_dict(r) for r in rows]


@app.get("/api/v1/devices/{device_id}/trend", tags=["devices"], dependencies=[Depends(app_auth)])
def trend(device_id: str, days: int = Query(7, ge=1, le=365), bucket: str = Query("day", pattern="^(hour|day)$")):
    """Degradation analysis: per-bucket averages and the efficiency slope (normal windows only)."""
    with SessionLocal() as db:
        get_device(db, device_id)
        rows = (db.query(WindowRecord)
                .filter(WindowRecord.device_id == device_id,
                        WindowRecord.ts >= utcnow() - timedelta(days=days))
                .order_by(WindowRecord.ts.asc()).all())
    buckets: dict = {}
    for r in rows:
        ts = r.ts if r.ts.tzinfo else r.ts.replace(tzinfo=utcnow().tzinfo)
        key = ts.strftime("%Y-%m-%d %H:00" if bucket == "hour" else "%Y-%m-%d")
        b = buckets.setdefault(key, {"eff": [], "health": [], "ppv": [], "n": 0, "abnormal": 0})
        b["n"] += 1
        if r.status != "Normal":
            b["abnormal"] += 1
        if r.status == "Normal" and r.efficiency is not None:
            b["eff"].append(r.efficiency)
        if r.health is not None:
            b["health"].append(r.health)
        if r.ppv is not None:
            b["ppv"].append(r.ppv)
    mean = lambda v: float(np.mean(v)) if v else None
    series = [{"period": k, "windows": b["n"], "abnormal_share": b["abnormal"] / b["n"],
               "efficiency": mean(b["eff"]), "health": mean(b["health"]), "pv_power": mean(b["ppv"])}
              for k, b in buckets.items()]
    pts = [(i, s["efficiency"]) for i, s in enumerate(series) if s["efficiency"] is not None]
    slope_pct, verdict = None, "Not enough data (need at least 3 periods)"
    if len(pts) >= 3:
        x, y = np.array(pts).T
        slope = np.polyfit(x, y, 1)[0]
        slope_pct = float(slope / max(abs(np.mean(y)), 1e-9) * 100)
        verdict = ("Efficiency is declining - plan an inspection" if slope_pct < -0.5
                   else "No significant degradation")
    return {"bucket": bucket, "series": series, "efficiency_slope_pct_per_period": slope_pct, "verdict": verdict}


@app.get("/api/v1/alerts", tags=["alerts"], dependencies=[Depends(app_auth)])
def alerts(device_id: str | None = None, unacknowledged: bool = False, limit: int = Query(100, le=1000)):
    with SessionLocal() as db:
        q = db.query(Alert)
        if device_id:
            q = q.filter(Alert.device_id == device_id)
        if unacknowledged:
            q = q.filter(Alert.acknowledged.is_(False))
        return [alert_to_dict(a) for a in q.order_by(Alert.id.desc()).limit(limit).all()]


@app.post("/api/v1/alerts/{alert_id}/ack", tags=["alerts"], dependencies=[Depends(app_auth)])
def ack(alert_id: int):
    with SessionLocal() as db:
        a = db.get(Alert, alert_id)
        if not a:
            raise HTTPException(404, "Unknown alert")
        a.acknowledged = True
        db.commit()
        return alert_to_dict(a)


@app.get("/api/v1/devices/{device_id}/stats", tags=["devices"], dependencies=[Depends(app_auth)])
def stats(device_id: str, hours: int = Query(24, ge=1, le=24 * 90)):
    """Counts of each diagnosis in the period (for a pie / bar chart in the app)."""
    with SessionLocal() as db:
        get_device(db, device_id)
        rows = (db.query(WindowRecord.label, func.count(WindowRecord.id))
                .filter(WindowRecord.device_id == device_id,
                        WindowRecord.ts >= utcnow() - timedelta(hours=hours))
                .group_by(WindowRecord.label).all())
    return {"hours": hours, "labels": {k: n for k, n in rows}}


# ------------------------------------------------------------------ live push
@app.websocket("/ws/devices/{device_id}")
async def ws_device(ws: WebSocket, device_id: str, api_key: str = ""):
    """Live stream: {"type": "reading"|"window"|"alert", "device_id", "data"}. device_id "*" = all devices."""
    if settings.app_api_key and api_key != settings.app_api_key:
        await ws.close(code=4401)
        return
    await ws.accept()
    hub: Hub = STATE["hub"]
    q = hub.subscribe(device_id)
    try:
        while True:
            try:
                msg = await asyncio.wait_for(q.get(), timeout=25)
                await ws.send_json(msg)
            except asyncio.TimeoutError:
                await ws.send_json({"type": "ping"})      # keeps mobile connections alive
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        hub.unsubscribe(device_id, q)


# ------------------------------------------------------------------ web / mobile front end
# Mounted last so the API routes above take priority. Open http://<server>:8000/ in a browser.
from .settings import BACKEND_DIR  # noqa: E402

app.mount("/", StaticFiles(directory=BACKEND_DIR / "web", html=True), name="web")
