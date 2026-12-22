"""Sensor watchdog: timeout detection and auto-restart."""

from __future__ import annotations

import time
from typing import Callable


class SensorWatchdog:
    """Tracks per-sensor heartbeats, timeouts, and triggers auto-restart."""

    def __init__(self, timeouts_s: dict[str, float], max_failures: int = 3) -> None:
        self.timeouts_s = timeouts_s
        self.max_failures = max_failures
        now = time.monotonic()
        self._last_ok: dict[str, float] = {k: now for k in timeouts_s}
        self._failures: dict[str, int] = {k: 0 for k in timeouts_s}

    def heartbeat(self, sensor: str, now_s: float | None = None) -> None:
        now = time.monotonic() if now_s is None else now_s
        self._last_ok[sensor] = now
        self._failures[sensor] = 0

    def check(
        self,
        now_s: float | None = None,
        restart_cb: Callable[[str], None] | None = None,
    ) -> tuple[bool, list[str]]:
        """Return (all_healthy, list_of_timed_out_sensors)."""
        now = time.monotonic() if now_s is None else now_s
        timed_out: list[str] = []
        for sensor, timeout in self.timeouts_s.items():
            if now - self._last_ok.get(sensor, 0.0) > timeout:
                timed_out.append(sensor)
                self._failures[sensor] = self._failures.get(sensor, 0) + 1
                if self._failures[sensor] >= self.max_failures and restart_cb is not None:
                    restart_cb(sensor)
                    self._failures[sensor] = 0
        return (len(timed_out) == 0, timed_out)
