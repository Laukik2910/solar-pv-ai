"""MQTT bridge: subscribes to ESP32 telemetry and publishes the AI status back.

Topics (base = MQTT_BASE_TOPIC, default "solarpv"):
    <base>/<device_id>/telemetry   ESP32 -> backend   JSON readings
    <base>/<device_id>/status      backend -> ESP32   JSON {status,label,health,band} (retained)
"""
from __future__ import annotations

import json
import logging
import ssl

import paho.mqtt.client as mqtt

from .settings import settings

log = logging.getLogger("solarpv.mqtt")


class MqttBridge:
    def __init__(self):
        self.engine = None
        self.connected = False
        self.client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                                  client_id="solarpv-backend", clean_session=True)
        if settings.mqtt_username:
            self.client.username_pw_set(settings.mqtt_username, settings.mqtt_password)
        if settings.mqtt_tls:
            self.client.tls_set(cert_reqs=ssl.CERT_REQUIRED)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.client.reconnect_delay_set(min_delay=1, max_delay=30)

    def start(self, engine) -> None:
        self.engine = engine
        try:
            self.client.connect_async(settings.mqtt_host, settings.mqtt_port, keepalive=30)
            self.client.loop_start()
            log.info("MQTT connecting to %s:%s", settings.mqtt_host, settings.mqtt_port)
        except Exception as e:
            log.warning("MQTT not started (%s). HTTP ingestion still works.", e)

    def stop(self) -> None:
        self.client.loop_stop()
        try:
            self.client.disconnect()
        except Exception:
            pass

    def publish_status(self, device_id: str, status: dict) -> None:
        if self.connected:
            self.client.publish(f"{settings.mqtt_base_topic}/{device_id}/status",
                                json.dumps(status), qos=0, retain=True)

    # ---- callbacks (run in paho's network thread) ----
    def _on_connect(self, client, userdata, flags, reason_code, properties):
        self.connected = not reason_code.is_failure
        if self.connected:
            client.subscribe(f"{settings.mqtt_base_topic}/+/telemetry", qos=0)
            log.info("MQTT connected, subscribed to %s/+/telemetry", settings.mqtt_base_topic)
        else:
            log.warning("MQTT connect failed: %s", reason_code)

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        self.connected = False
        log.warning("MQTT disconnected (%s) - will retry", reason_code)

    def _on_message(self, client, userdata, msg):
        try:
            parts = msg.topic.split("/")
            device_id = parts[-2]
            payload = json.loads(msg.payload.decode("utf-8"))
            self.engine.ingest(device_id, payload)
        except Exception as e:
            log.warning("Bad MQTT message on %s: %s", msg.topic, e)
