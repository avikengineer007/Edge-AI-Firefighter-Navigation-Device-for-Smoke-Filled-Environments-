"""FLIR Lepton 3.5 (PureThermal) drivers: Live, Mock, and Replay."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
from ffnav.drivers.base import SensorDriver, ThermalFrame


class MockThermalDriver(SensorDriver):
    """Generates synthetic 160x120 radiometric frames with optional hot/person targets."""

    def __init__(self, width: int = 160, height: int = 120, scenario: str = "normal") -> None:
        self.width = width
        self.height = height
        self.scenario = scenario
        self._frame_id = 0
        self._opened = False

    def open(self) -> None:
        self._opened = True

    def read(self) -> ThermalFrame | None:
        if not self._opened:
            return None
        # Ambient ~25 C = 298.15 K = 29815 cK
        raw = np.full((self.height, self.width), 29815, dtype=np.uint16)
        if self.scenario == "person":
            # Warm person silhouette in center (~36 C = 30915 cK)
            raw[35:95, 65:95] = 30915
        elif self.scenario == "fire":
            # Hot fire region (~220 C = 49315 cK) on right
            raw[40:80, 110:150] = 49315
        elif self.scenario == "saturated":
            raw[:, :] = 65535

        self._frame_id += 1
        return ThermalFrame(
            timestamp_s=self.now(),
            raw_u16=raw,
            gain_mode="high",
            frame_id=self._frame_id,
        )

    def close(self) -> None:
        self._opened = False


class ReplayThermalDriver(SensorDriver):
    """Replays pre-recorded .npy/.npz thermal frames from disk."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._frames: np.ndarray | None = None
        self._idx = 0

    def open(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"Thermal replay file not found: {self.path}")
        data = np.load(self.path)
        self._frames = data["frames"] if isinstance(data, np.lib.npyio.NpzFile) else data
        self._idx = 0

    def read(self) -> ThermalFrame | None:
        if self._frames is None or self._idx >= len(self._frames):
            return None
        frame = self._frames[self._idx].astype(np.uint16, copy=False)
        self._idx += 1
        return ThermalFrame(timestamp_s=self.now(), raw_u16=frame, frame_id=self._idx)

    def close(self) -> None:
        self._frames = None


class LiveThermalDriver(SensorDriver):
    """Live PureThermal FLIR Lepton 3.5 UVC Y16 driver via OpenCV."""

    def __init__(self, device_index: int = 0, width: int = 160, height: int = 120) -> None:
        self.device_index = device_index
        self.width = width
        self.height = height
        self._cap: Any = None
        self._frame_id = 0

    def open(self) -> None:
        import cv2
        self._cap = cv2.VideoCapture(self.device_index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open PureThermal UVC device {self.device_index}")
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"Y16 "))
        self._cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

    def read(self) -> ThermalFrame | None:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        self._frame_id += 1
        return ThermalFrame(
            timestamp_s=self.now(),
            raw_u16=frame.astype(np.uint16, copy=False),
            frame_id=self._frame_id,
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
