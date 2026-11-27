"""Backend settings - all from environment variables (or a .env file).

Local defaults work out of the box; for the cloud phase you only change env vars.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))      # reuse the solarpv AI package


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


_load_dotenv(BACKEND_DIR / ".env")


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    # --- database (SQLite locally; set a postgresql:// URL in the cloud) ---
    database_url: str = os.getenv("DATABASE_URL", f"sqlite:///{BACKEND_DIR / 'solarpv.db'}")

    # --- AI model ---
    model_set: str = os.getenv("MODEL_SET", "hardware")          # hardware = ESP32 signals only
    models_dir: str = os.getenv("MODELS_DIR", str(PROJECT_ROOT / "models"))

    # --- security (empty = auth disabled, fine for local development only) ---
    app_api_key: str = os.getenv("APP_API_KEY", "")             # mobile app -> backend
    device_api_key: str = os.getenv("DEVICE_API_KEY", "")       # ESP32 -> backend (HTTP)
    cors_origins: list[str] = os.getenv("CORS_ORIGINS", "*").split(",")

    # --- MQTT ---
    mqtt_enabled: bool = _bool("MQTT_ENABLED", True)
    mqtt_host: str = os.getenv("MQTT_HOST", "localhost")
    mqtt_port: int = int(os.getenv("MQTT_PORT", "1883"))
    mqtt_username: str = os.getenv("MQTT_USERNAME", "")
    mqtt_password: str = os.getenv("MQTT_PASSWORD", "")
    mqtt_tls: bool = _bool("MQTT_TLS", False)
    mqtt_base_topic: str = os.getenv("MQTT_BASE_TOPIC", "solarpv")  # solarpv/<device_id>/telemetry

    # --- behaviour ---
    online_timeout_s: int = int(os.getenv("ONLINE_TIMEOUT_S", "30"))
    alert_cooldown_s: int = int(os.getenv("ALERT_COOLDOWN_S", "300"))
    # Number of consecutive abnormal windows before an alert is raised (avoids one-off noise)
    alert_confirm_windows: int = int(os.getenv("ALERT_CONFIRM_WINDOWS", "2"))


settings = Settings()
