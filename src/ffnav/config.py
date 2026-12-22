"""YAML configuration loader and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml


def load_config(path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Load and validate YAML configuration."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Configuration root must be a mapping.")
    required_sections = ("system", "sensors", "hazards", "ml", "fusion", "guidance", "alerts", "health")
    for sec in required_sections:
        if sec not in cfg:
            raise ValueError(f"Missing required config section: '{sec}'")
    return cfg
