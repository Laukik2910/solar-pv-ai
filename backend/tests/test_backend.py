"""Backend tests (HTTP ingestion, AI decisions, alerts, history, live WebSocket).

    cd backend && python -m pytest tests -q
Needs trained models (python scripts/train.py) and data (real or synthetic sample).
"""
import os
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
os.environ.update(MQTT_ENABLED="false", DATABASE_URL=f"sqlite:///{BACKEND / 'test_solarpv.db'}",
                  APP_API_KEY="app-key", DEVICE_API_KEY="dev-key", ALERT_CONFIRM_WINDOWS="2")
(BACKEND / "test_solarpv.db").unlink(missing_ok=True)
sys.path.insert(0, str(BACKEND))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from simulator import load  # noqa: E402

APP = {"X-API-Key": "app-key"}
DEV = {"X-Device-Key": "dev-key"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def send(client, dev, samples, batch=100):
    out = []
    for i in range(0, len(samples), batch):
        r = client.post(f"/api/v1/devices/{dev}/telemetry", json={"samples": samples[i:i + batch]}, headers=DEV)
        assert r.status_code == 200, r.text
        out += r.json()["windows"]
    return out


def test_auth(client):
    assert client.post("/api/v1/devices/x/telemetry", json={"vpv": 1}).status_code == 401
    assert client.get("/api/v1/devices").status_code == 401


def test_model_info(client):
    r = client.get("/api/v1/model", headers=APP).json()
    assert r["window_size"] > 0 and "Normal" in r["classes"]


def test_normal_stream(client):
    w = send(client, "node-01", load(0, 0.9)[:2000])
    assert len(w) >= 5
    normal = sum(x["prediction"]["status"] == "Normal" for x in w)
    assert normal / len(w) > 0.6
    st = client.get("/api/v1/devices/node-01/status", headers=APP).json()
    assert st["device"]["online"] and st["latest"] and st["live"]["Vpv"] > 0


def test_fault_raises_alert(client):
    w = send(client, "node-02", load(4, 0.9)[:2000])
    assert any(x["prediction"]["status"] != "Normal" for x in w)
    alerts = client.get("/api/v1/alerts?device_id=node-02", headers=APP).json()
    assert alerts, "expected an alert after consecutive abnormal windows"
    a = client.post(f"/api/v1/alerts/{alerts[0]['id']}/ack", headers=APP).json()
    assert a["acknowledged"]


def test_bad_sensor(client):
    bad = [{"vpv": 85, "ipv": 2.3, "vac": 100, "iac": 0.6, "freq": 999}] * 400
    w = send(client, "node-03", bad)
    assert all(x["prediction"]["status"] == "Sensor / data problem" for x in w)
    w = send(client, "node-04", [{**s, "temp": -127} for s in load(0, 0.9)[:400]])
    assert w[0]["prediction"]["status"] == "Sensor / data problem"
    missing = [{"vpv": 85, "ipv": 2.3}] * 400
    w = send(client, "node-03", missing)
    assert "missing" in w[0]["prediction"]["issues"][0]


def test_history_trend_stats(client):
    h = client.get("/api/v1/devices/node-01/history?minutes=60", headers=APP).json()
    assert len(h) >= 5 and "readings" in h[0]
    t = client.get("/api/v1/devices/node-01/trend?days=1&bucket=hour", headers=APP).json()
    assert t["series"]
    s = client.get("/api/v1/devices/node-01/stats", headers=APP).json()
    assert sum(s["labels"].values()) >= 5
    assert len(client.get("/api/v1/devices", headers=APP).json()) >= 3


def test_websocket(client):
    with client.websocket_connect("/ws/devices/node-05?api_key=app-key") as ws:
        send(client, "node-05", load(0, 0.9)[:400])
        types = {ws.receive_json()["type"] for _ in range(3)}
        assert "window" in types or "reading" in types
