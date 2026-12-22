"""Base sensor interfaces and standardized data structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import time
import numpy as np


@dataclass(slots=True)
class ThermalFrame:
    """Radiometric thermal frame."""
    timestamp_s: float
    raw_u16: np.ndarray  # shape (H, W), dtype uint16, centi-Kelvin
    gain_mode: str = "high"
    frame_id: int = 0


@dataclass(slots=True)
class RadarPoint:
    """Single 3D point from mmWave radar."""
    x_m: float
    y_m: float
    z_m: float
    doppler_mps: float = 0.0

    @property
    def range_m(self) -> float:
        return float((self.x_m ** 2 + self.y_m ** 2 + self.z_m ** 2) ** 0.5)


@dataclass(slots=True)
class RadarFrame:
    """Collection of radar points for one scan."""
    timestamp_s: float
    points: list[RadarPoint] = field(default_factory=list)
    frame_id: int = 0


@dataclass(slots=True)
class ImuSample:
    """Orientation and motion sample from BNO085."""
    timestamp_s: float
    roll_deg: float
    pitch_deg: float
    yaw_deg: float
    accel_mps2: tuple[float, float, float] = (0.0, 0.0, 9.81)


class SensorDriver(ABC):
    """Abstract base class for Live, Mock, and Replay sensor drivers."""

    @abstractmethod
    def open(self) -> None:
        """Initialize sensor connection or replay source."""

    @abstractmethod
    def read(self) -> object | None:
        """Read latest sample/frame, or None if unavailable/timed out."""

    @abstractmethod
    def close(self) -> None:
        """Release sensor resources."""

    @staticmethod
    def now() -> float:
        return time.monotonic()
