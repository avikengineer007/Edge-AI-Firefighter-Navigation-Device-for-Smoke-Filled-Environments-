"""Alert prioritization and rate-limiting."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any
from ffnav.guidance.engine import GuidanceDecision


@dataclass(slots=True)
class AlertEvent:
    """Dispatched alert with priority."""
    command: str
    priority: int  # 3=critical (stop/unknown), 2=warning (left/right), 1=info (clear)
    reason: str
    timestamp_s: float


class AlertManager:
    """Prioritizes and rate-limits alerts to prevent user overload."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        a_cfg = cfg["alerts"]
        self.rate_limit_s = float(a_cfg["rate_limit_s"])
        self.critical_rate_limit_s = float(a_cfg["critical_rate_limit_s"])
        self._last_sent: dict[str, float] = {}

    @staticmethod
    def _priority(command: str) -> int:
        if command in ("stop", "unknown"):
            return 3
        if command in ("left", "right"):
            return 2
        return 1

    def should_emit(self, decision: GuidanceDecision, now_s: float | None = None) -> AlertEvent | None:
        now = time.monotonic() if now_s is None else now_s
        prio = self._priority(decision.command)
        limit = self.critical_rate_limit_s if prio == 3 else self.rate_limit_s
        last = self._last_sent.get(decision.command, -1e9)
        if now - last < limit:
            return None
        self._last_sent[decision.command] = now
        return AlertEvent(
            command=decision.command,
            priority=prio,
            reason=decision.reason,
            timestamp_s=now,
        )
