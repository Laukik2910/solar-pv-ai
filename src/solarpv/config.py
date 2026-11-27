"""Load the YAML config and resolve paths relative to the project root."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["classes"] = {int(k): v for k, v in cfg["classes"].items()}
    cfg["health"]["bands"] = {int(k): v for k, v in cfg["health"]["bands"].items()}
    return cfg


def resolve(path: str | Path) -> Path:
    """Paths in the config are relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def class_names(cfg: dict) -> dict[int, str]:
    return {k: v["name"] for k, v in cfg["classes"].items()}
