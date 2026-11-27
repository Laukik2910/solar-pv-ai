# Solar PV AI – Backend

The backend sits between the ESP32 and the mobile app:

```
ESP32 ──MQTT──► broker ──► backend ──► window buffer ──► AI model (hardware set)
  ▲                          │                               │
  └──── status (MQTT) ◄──────┤                               ▼
                             ├── SQLite / PostgreSQL ◄── readings, predictions, alerts
mobile app ◄── REST + WebSocket ┘
```

- **Ingestion:** MQTT (`solarpv/<device_id>/telemetry`), or HTTP POST as a fallback or for testing. Both paths run the same code.
- **AI:** reuses the trained `models/hardware/bundle.joblib`. Samples are buffered per device. Every `window_size` samples (200), the full pipeline runs: plausibility check, features, Isolation Forest, classifier, decision rule, health score.
- **Storage:** one row per analysed window (averaged readings plus the decision), and alerts. Alerts need 2 consecutive abnormal windows and have a 5-minute cooldown per label.
- **Back-channel:** the latest status is published to `solarpv/<device_id>/status` (retained), so the ESP32 can light its LEDs.
- **App API:** REST for screens and history, plus a WebSocket for live updates.

## 0. The app (web + Android)

The backend also serves the monitoring app. Open **http://localhost:8000/** on the laptop, or **http://<laptop-ip>:8000/** on a phone on the same Wi-Fi.

| Screen | What it shows |
|---|---|
| **Now** | Health dial (0–100), current diagnosis, AI confidence, anomaly score, what to do, and progress towards the next analysis. Live DC readings (voltage, current, power), AC readings (voltage, current, power, frequency, efficiency) and environment (irradiance, panel temperature). Last-24-hour summary, and the AI's probability for every condition. |
| **Live** | Rolling charts of power, PV voltage and current, irradiance and temperature, plus health and anomaly for each analysis |
| **Alerts** | Alerts with severity, message and recommended action. Acknowledge one or all. New alerts pop up with vibration and sound. |
| **History** | 1 h, 24 h, 7 days or 30 days of health, power and efficiency; diagnosis breakdown; degradation check |
| **Settings** | Server address and app key, device name and location, alert options, AI model information |

For the Android APK, see `android/README.md`.

## 1. Run locally

From the project root:

```bash
pip install -r requirements.txt -r backend/requirements.txt
python scripts/train.py --sets hardware         # the backend needs models/hardware/
cd backend
cp .env.example .env                            # optional: set API keys
```

Start an MQTT broker. Use either option:
- Mosquitto: install it, then run `mosquitto -c mosquitto/mosquitto.conf`
- Pure Python: `pip install amqtt`, then run `amqtt`

Then start the backend:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- Open **http://localhost:8000/docs** for interactive API docs where you can try every endpoint.
- No broker? Set `MQTT_ENABLED=false` and use HTTP ingestion.
- Docker alternative: `docker compose up --build` from `backend/`. It starts both the broker and the backend.

## 2. Test without hardware: the ESP32 simulator

In a second terminal, from `backend/`:

```bash
python simulator.py --device node-01 --scenario 0                  # normal data over HTTP
python simulator.py --device node-01 --scenario 4 --mqtt localhost # shading fault over MQTT
python simulator.py --device node-01 --demo 1 --loop               # normal -> F1 -> normal, forever
```

The simulator replays GPVS recordings (from the unseen test region by default) in the ESP32 JSON format.

Automated tests: `python -m pytest tests -q`

## 3. Connect the real ESP32

1. Open `esp32/solarpv_node/solarpv_node.ino` in the Arduino IDE (ESP32 board package).
2. Install the libraries PubSubClient, ArduinoJson (v7), OneWire and DallasTemperature.
3. Set the Wi-Fi details, `MQTT_HOST` (the IP of the PC running the broker) and `DEVICE_ID`.
4. Calibrate every `CAL_*` constant against a multimeter before trusting any prediction.
5. AC sensing must use isolated sensor modules only.

> **Before trusting predictions from the prototype**
>
> The model was trained on GPVS laboratory data (a different scale and sampling rate). Do these three steps first:
> 1. Record a few minutes of **normal** operation.
> 2. Run `python scripts/calibrate_reference.py normal.csv --model hardware`. This sets the per-unit reference to your system.
> 3. Validate with safely created faults, such as shading part of the panel or disconnecting a string. Retrain with labelled prototype data where possible.

## 4. API reference (for the mobile app)

**Authentication**
- The app sends the header `X-API-Key: <APP_API_KEY>`.
- The ESP32 over HTTP sends `X-Device-Key: <DEVICE_API_KEY>`.
- The WebSocket uses the query parameter `?api_key=...`.
- If the keys are empty in `.env`, authentication is off. Use that for local development only.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Server, model and MQTT status |
| GET | `/api/v1/model` | Model info: classes, window size, test metrics |
| POST | `/api/v1/devices/{id}/telemetry` | HTTP ingestion (ESP32 fallback, simulator) |
| GET | `/api/v1/devices` | Device list with online flag, latest status and health |
| PATCH | `/api/v1/devices/{id}` | Rename a device or set its location `{name, location}` |
| GET | `/api/v1/devices/{id}/status` | **Home screen**: device, live reading, latest window and prediction, buffer progress, 24 h normal share, open alerts |
| GET | `/api/v1/devices/{id}/history?minutes=60&max_points=300` | Analysed windows for charts (oldest first) |
| GET | `/api/v1/devices/{id}/trend?days=7&bucket=day` | Hourly or daily averages, efficiency slope and degradation verdict |
| GET | `/api/v1/devices/{id}/stats?hours=24` | Count of each diagnosis (pie chart) |
| GET | `/api/v1/alerts?device_id=&unacknowledged=true` | Alerts, newest first |
| POST | `/api/v1/alerts/{id}/ack` | Acknowledge an alert |
| WS | `/ws/devices/{id}?api_key=` | Live stream (`id = *` streams all devices) |

**Telemetry payload (ESP32 → backend)**

```json
{"device_id": "node-01", "seq": 42,
 "samples": [{"vpv": 85.1, "ipv": 2.31, "vac": 230.2, "iac": 0.16, "freq": 50.01, "temp": 39.2, "irr": 780}]}
```

- A single reading without `samples` is also accepted.
- Accepted field aliases: `pv_voltage`, `pv_current`, `ac_voltage`, `ac_current`, `frequency`, `temperature`, `irradiance`.

**WebSocket messages (backend → app)**

```json
{"type": "reading", "device_id": "node-01", "data": {"Vpv": 85.1, "Ipv": 2.31, "Ppv": 196.6, "Vabc": 230.2, "Iabc": 0.16, "Pac": 36.8, "Vf": 50.0, "Temp": 39.2, "Irr": 780}}
{"type": "window",  "device_id": "node-01", "data": { ...same as one history item... }}
{"type": "alert",   "device_id": "node-01", "data": {"id": 7, "severity": "warning", "label": "...", "message": "...", "recommendation": "..."}}
{"type": "ping"}
```

**One analysed window** (a history item, `latest` in status, or `window` on the WebSocket):

```json
{"id": 128, "ts": "2026-11-26T11:48:58+00:00", "n_samples": 200,
 "readings":  {"vpv": 85.0, "ipv": 2.3, "ppv": 196.0, "vac": 100.1, "iac": 0.66, "pac": 66.2,
               "freq": 50.0, "efficiency": 0.34, "temp": 38.1, "irradiance": 800.2},
 "prediction": {"status": "Normal | Fault | Unknown anomaly | Sensor / data problem",
                "label": "Normal", "group": "Normal", "confidence": 0.97, "anomaly_score": 0.07,
                "is_anomaly": false, "probabilities": {"Normal": 0.97, "...": 0.01},
                "issues": [], "recommendation": "No action needed."},
 "health": {"score": 92.5, "band": "Healthy"}}
```

All timestamps are UTC (ISO-8601).

## 5. Ready for the cloud phase

Everything is configured through environment variables, so moving to the cloud doesn't change the code:

| What | Local | Cloud |
|---|---|---|
| `DATABASE_URL` | SQLite file | `postgresql+psycopg://...` |
| MQTT broker | Mosquitto / amqtt | Managed broker with TLS, `MQTT_TLS=true` and port 8883 |
| Authentication | Keys optional | `APP_API_KEY` and `DEVICE_API_KEY` required |
| Packaging | — | The Dockerfile is ready for any container host |
