"""TI IWR6843AOPEVM mmWave radar drivers: Live, Mock, and Replay."""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any
from ffnav.drivers.base import RadarFrame, RadarPoint, SensorDriver

# Standard TI mmWave SDK Out-of-Box demo magic word
MAGIC_WORD = b"\x02\x01\x04\x03\x06\x05\x08\x07"


def parse_ti_tlv_packet(buf: bytes) -> list[RadarPoint]:
    """Parse a single TI mmWave OOB TLV packet into RadarPoints.

    Header: 40 bytes (magic 8B, version 4B, totalPacketLen 4B, platform 4B,
    frameNumber 4B, timeCpuCycles 4B, numDetectedObj 4B, numTLVs 4B, subFrameNumber 4B).
    TLV Type 1: Detected points, each 16 bytes (x, y, z, doppler as float32).
    """
    idx = buf.find(MAGIC_WORD)
    if idx < 0 or len(buf) - idx < 40:
        return []
    header = struct.unpack_from("<8s8I", buf, idx)
    total_len = header[2]
    num_tlvs = header[7]
    if len(buf) - idx < total_len:
        return []

    points: list[RadarPoint] = []
    offset = idx + 40
    for _ in range(num_tlvs):
        if offset + 8 > idx + total_len:
            break
        tlv_type, tlv_len = struct.unpack_from("<2I", buf, offset)
        offset += 8
        if tlv_type == 1:
            num_pts = tlv_len // 16
            for i in range(num_pts):
                if offset + (i + 1) * 16 > idx + total_len:
                    break
                x, y, z, doppler = struct.unpack_from("<4f", buf, offset + i * 16)
                points.append(RadarPoint(x_m=x, y_m=y, z_m=z, doppler_mps=doppler))
        offset += tlv_len
    return points


class MockRadarDriver(SensorDriver):
    """Generates synthetic radar point clouds."""

    def __init__(self, scenario: str = "clear") -> None:
        self.scenario = scenario
        self._frame_id = 0
        self._opened = False

    def open(self) -> None:
        self._opened = True

    def read(self) -> RadarFrame | None:
        if not self._opened:
            return None
        pts: list[RadarPoint] = []
        if self.scenario == "close_obstacle":
            pts = [
                RadarPoint(x_m=0.05, y_m=0.8, z_m=0.0),
                RadarPoint(x_m=-0.05, y_m=0.85, z_m=0.05),
            ]
        elif self.scenario == "left_obstacle":
            pts = [
                RadarPoint(x_m=-1.2, y_m=1.5, z_m=0.0),
                RadarPoint(x_m=-1.1, y_m=1.55, z_m=0.0),
            ]
        self._frame_id += 1
        return RadarFrame(timestamp_s=self.now(), points=pts, frame_id=self._frame_id)

    def close(self) -> None:
        self._opened = False


class ReplayRadarDriver(SensorDriver):
    """Replays JSONL radar scans from disk."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lines: list[str] = []
        self._idx = 0

    def open(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"Radar replay file not found: {self.path}")
        self._lines = self.path.read_text(encoding="utf-8").splitlines()
        self._idx = 0

    def read(self) -> RadarFrame | None:
        if self._idx >= len(self._lines):
            return None
        rec = json.loads(self._lines[self._idx])
        self._idx += 1
        pts = [RadarPoint(**p) for p in rec.get("points", [])]
        return RadarFrame(timestamp_s=self.now(), points=pts, frame_id=self._idx)

    def close(self) -> None:
        self._lines = []


class LiveRadarDriver(SensorDriver):
    """Live TI IWR6843AOPEVM UART driver."""

    def __init__(self, data_port: str = "/dev/ttyUSB1", data_baud: int = 921600) -> None:
        self.data_port = data_port
        self.data_baud = data_baud
        self._ser: Any = None
        self._buf = bytearray()
        self._frame_id = 0

    def open(self) -> None:
        import serial
        self._ser = serial.Serial(self.data_port, self.data_baud, timeout=0.05)

    def read(self) -> RadarFrame | None:
        if self._ser is None:
            return None
        chunk = self._ser.read(4096)
        if chunk:
            self._buf.extend(chunk)
        pts = parse_ti_tlv_packet(bytes(self._buf))
        if not pts and len(self._buf) > 8192:
            self._buf = self._buf[-4096:]
            return None
        if pts:
            self._buf.clear()
        self._frame_id += 1
        return RadarFrame(timestamp_s=self.now(), points=pts, frame_id=self._frame_id)

    def close(self) -> None:
        if self._ser is not None:
            self._ser.close()
            self._ser = None
