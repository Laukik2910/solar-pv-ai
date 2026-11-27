"""ESP32 simulator - replays GPVS (or synthetic) recordings as if they came from the ESP32.

Lets you test the backend and the mobile app before the hardware is ready.

    # over HTTP (no broker needed)
    python simulator.py --device node-01 --scenario 0 --http http://localhost:8000
    # over MQTT (broker running)
    python simulator.py --device node-01 --scenario 4 --mqtt localhost
    # demo: 60 s normal, then the fault, then normal again
    python simulator.py --device node-01 --demo 4 --http http://localhost:8000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from solarpv.config import load_config  # noqa: E402
from solarpv.data import find_data_dir, read_gpvs_file  # noqa: E402

cfg = load_config()


def load(scenario: int, start_fraction: float):
    df = read_gpvs_file(find_data_dir(cfg) / cfg["data"]["file_pattern"].format(idx=scenario), cfg["signals"])
    df = df.iloc[int(len(df) * start_fraction):].reset_index(drop=True)
    rng = np.random.default_rng(scenario)
    # Payload in "ESP32 naming"; temperature / irradiance are simulated (not in GPVS)
    return [{"vpv": r.Vpv, "ipv": r.Ipv, "vac": r.Vabc, "iac": r.Iabc, "freq": r.Vf,
             "temp": round(38 + rng.normal(0, 0.3), 2), "irr": round(800 + rng.normal(0, 5), 1)}
            for r in df.itertuples()]


class Sender:
    def __init__(self, args):
        self.args = args
        if args.mqtt:
            import paho.mqtt.client as mqtt
            self.c = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                                 client_id=f"sim-{args.device}")
            if args.mqtt_user:
                self.c.username_pw_set(args.mqtt_user, args.mqtt_pass)
            self.c.connect(args.mqtt, args.mqtt_port)
            self.c.loop_start()
        else:
            import httpx
            self.h = httpx.Client(base_url=args.http, timeout=30,
                                  headers={"X-Device-Key": args.device_key} if args.device_key else {})

    def send(self, samples):
        body = {"device_id": self.args.device, "ts": int(time.time() * 1000), "samples": samples}
        if self.args.mqtt:
            self.c.publish(f"{self.args.topic}/{self.args.device}/telemetry", json.dumps(body))
            return None
        r = self.h.post(f"/api/v1/devices/{self.args.device}/telemetry", json=body)
        r.raise_for_status()
        return r.json()


def stream(sender, samples, args, seconds=None):
    t0 = time.time()
    for i in range(0, len(samples), args.batch):
        res = sender.send(samples[i:i + args.batch])
        for w in (res or {}).get("windows", []):
            p, h = w["prediction"], w["health"]
            print(f"  window -> {p['label']:<38} conf {p['confidence']:.2f}  health {h['score']}")
        time.sleep(args.interval)
        if seconds and time.time() - t0 > seconds:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="node-01")
    ap.add_argument("--scenario", type=int, default=0, help="GPVS file index 0-7")
    ap.add_argument("--demo", type=int, default=None, help="normal -> this fault -> normal")
    ap.add_argument("--start-fraction", type=float, default=0.85, help="0.85 = unseen test region")
    ap.add_argument("--batch", type=int, default=50, help="samples per message")
    ap.add_argument("--interval", type=float, default=0.25, help="seconds between messages")
    ap.add_argument("--http", default="http://localhost:8000")
    ap.add_argument("--device-key", default="")
    ap.add_argument("--mqtt", default=None, help="broker host (use MQTT instead of HTTP)")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--mqtt-user", default="")
    ap.add_argument("--mqtt-pass", default="")
    ap.add_argument("--topic", default="solarpv")
    ap.add_argument("--loop", action="store_true", help="repeat forever")
    a = ap.parse_args()
    s = Sender(a)
    while True:
        if a.demo is not None:
            print("Phase 1: normal");  stream(s, load(0, a.start_fraction), a, seconds=60)
            print(f"Phase 2: fault F{a.demo}"); stream(s, load(a.demo, a.start_fraction), a, seconds=60)
            print("Phase 3: normal");  stream(s, load(0, a.start_fraction), a, seconds=60)
        else:
            print(f"Streaming scenario F{a.scenario} as device '{a.device}'")
            stream(s, load(a.scenario, a.start_fraction), a)
        if not a.loop:
            break


if __name__ == "__main__":
    main()
