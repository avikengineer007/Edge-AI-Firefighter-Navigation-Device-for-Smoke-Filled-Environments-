"""Structured JSONL black-box logger with size-based rotation."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any


class BlackBoxLogger:
    """Logs timestamped telemetry, decisions, and faults to disk."""

    def __init__(self, log_dir: str | Path = "logs/blackbox", max_bytes: int = 10_485_760) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.log_path = self.log_dir / "blackbox.jsonl"

    def log(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.log_path.exists() and self.log_path.stat().st_size >= self.max_bytes:
            rotated = self.log_dir / f"blackbox_{int(time.time())}.jsonl"
            self.log_path.replace(rotated)
        record = {"ts": time.time(), "type": event_type, **payload}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
