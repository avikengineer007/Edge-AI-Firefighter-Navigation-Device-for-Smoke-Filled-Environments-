"""Offline earpiece audio cues and L/R haptic vibration drivers."""

from __future__ import annotations

from typing import Any


class AudioCuePlayer:
    """Offline audio cue player (logs/prints in mock mode; plays WAV/beeps on Pi)."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.last_cue: str | None = None

    def play(self, command: str) -> None:
        if not self.enabled:
            return
        self.last_cue = command


class HapticController:
    """Left/Right PWM vibration motor controller with laptop mock fallback."""

    def __init__(self, left_pin: int = 12, right_pin: int = 13, mock: bool = True) -> None:
        self.left_pin = left_pin
        self.right_pin = right_pin
        self.mock = mock
        self.last_pattern: tuple[float, float] = (0.0, 0.0)
        self._gpio: Any = None

    def pulse(self, command: str) -> tuple[float, float]:
        """Set (left_duty, right_duty) in [0.0, 1.0] based on command."""
        if command == "left":
            pat = (0.8, 0.0)
        elif command == "right":
            pat = (0.0, 0.8)
        elif command in ("stop", "unknown"):
            pat = (1.0, 1.0)
        else:
            pat = (0.0, 0.0)
        self.last_pattern = pat
        return pat
