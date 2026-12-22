"""BNO085 IMU drivers: Live, Mock, and Replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from ffnav.drivers.base import ImuSample, SensorDriver


class MockImuDriver(SensorDriver):
    """Generates synthetic IMU orientation samples."""

    def __init__(self) -> None:
        self._opened = False

    def open(self) -> None:
        self._opened = True

    def read(self) -> ImuSample | None:
        if not self._opened:
            return None
        return ImuSample(timestamp_s=self.now(), roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0)

    def close(self) -> None:
        self._opened = False


class ReplayImuDriver(SensorDriver):
    """Replays JSONL IMU samples from disk."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lines: list[str] = []
        self._idx = 0

    def open(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"IMU replay file not found: {self.path}")
        self._lines = self.path.read_text(encoding="utf-8").splitlines()
        self._idx = 0

    def read(self) -> ImuSample | None:
        if self._idx >= len(self._lines):
            return None
        rec = json.loads(self._lines[self._idx])
        self._idx += 1
        return ImuSample(
            timestamp_s=self.now(),
            roll_deg=float(rec.get("roll_deg", 0.0)),
            pitch_deg=float(rec.get("pitch_deg", 0.0)),
            yaw_deg=float(rec.get("yaw_deg", 0.0)),
        )

    def close(self) -> None:
        self._lines = []


class LiveImuDriver(SensorDriver):
    """Live BNO085 I2C driver (requires adafruit-circuitpython-bno08x on Pi)."""

    def __init__(self, i2c_bus: int = 1, i2c_addr: int = 0x4A) -> None:
        self.i2c_bus = i2c_bus
        self.i2c_addr = i2c_addr
        self._bno: Any = None

    def open(self) -> None:
        import board
        import busio
        from adafruit_bno08x.i2c import BNO08X_I2C
        from adafruit_bno08x import BNO_REPORT_ROTATION_VECTOR
        i2c = busio.I2C(board.SCL, board.SDA)
        self._bno = BNO08X_I2C(i2c, address=self.i2c_addr)
        self._bno.enable_feature(BNO_REPORT_ROTATION_VECTOR)

    def read(self) -> ImuSample | None:
        if self._bno is None:
            return None
        qi, qj, qk, qr = self._bno.quaternion
        # Convert quaternion to Euler degrees (approx)
        import math
        sinr_cosp = 2 * (qr * qi + qj * qk)
        cosr_cosp = 1 - 2 * (qi * qi + qj * qj)
        roll = math.degrees(math.atan2(sinr_cosp, cosr_cosp))
        sinp = 2 * (qr * qj - qk * qi)
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, sinp))))
        siny_cosp = 2 * (qr * qk + qi * qj)
        cosy_cosp = 1 - 2 * (qj * qj + qk * qk)
        yaw = math.degrees(math.atan2(siny_cosp, cosy_cosp))
        return ImuSample(timestamp_s=self.now(), roll_deg=roll, pitch_deg=pitch, yaw_deg=yaw)

    def close(self) -> None:
        self._bno = None
