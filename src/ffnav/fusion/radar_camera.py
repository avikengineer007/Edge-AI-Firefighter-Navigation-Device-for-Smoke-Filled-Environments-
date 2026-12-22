"""Radar-to-thermal camera calibration, matching, and radar-only obstacle reporting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import yaml
from ffnav.drivers.base import RadarPoint


@dataclass(slots=True)
class Detection:
    """2D object detection in thermal image coordinates."""
    label: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)


@dataclass(slots=True)
class FusedObstacle:
    """Unified obstacle/detection with optional range and zone."""
    label: str
    conf: float
    x_norm: float        # [0, 1] horizontal position in view
    range_m: float | None
    source: str          # "fused", "camera_only", "radar_only"


@dataclass(slots=True)
class RadarCameraCalib:
    """Extrinsic + intrinsic projection from radar (x, y, z) to thermal (u, v)."""
    fx: float = 140.0
    fy: float = 140.0
    cx: float = 80.0
    cy: float = 60.0
    tx_m: float = 0.0
    ty_m: float = 0.0
    tz_m: float = 0.0

    @classmethod
    def from_yaml(cls, path: str | Path) -> RadarCameraCalib:
        p = Path(path)
        if not p.exists():
            return cls()
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls(**{k: float(v) for k, v in data.items() if hasattr(cls, k)})

    def project(self, pt: RadarPoint) -> tuple[float, float] | None:
        """Project radar point (x=right, y=forward, z=up) to pixel (u, v)."""
        depth = pt.y_m + self.ty_m
        if depth <= 0.1:
            return None
        u = self.fx * ((pt.x_m + self.tx_m) / depth) + self.cx
        v = self.cy - self.fy * ((pt.z_m + self.tz_m) / depth)
        return (u, v)


def fuse_detections_and_radar(
    detections: list[Detection],
    radar_points: list[RadarPoint],
    calib: RadarCameraCalib,
    img_width: int = 160,
    img_height: int = 120,
    match_max_px_dist: float = 25.0,
) -> list[FusedObstacle]:
    """Match camera detections with radar range and report unmatched radar obstacles."""
    projected: list[tuple[RadarPoint, float, float]] = []
    for pt in radar_points:
        uv = calib.project(pt)
        if uv is not None:
            u, v = uv
            if 0 <= u < img_width and 0 <= v < img_height:
                projected.append((pt, u, v))

    used_radar = set()
    fused: list[FusedObstacle] = []

    for det in detections:
        best_idx = -1
        best_dist = match_max_px_dist
        for idx, (pt, u, v) in enumerate(projected):
            d = float(np.hypot(u - det.cx, v - det.cy))
            if d < best_dist:
                best_dist = d
                best_idx = idx
        if best_idx >= 0:
            used_radar.add(best_idx)
            rng = projected[best_idx][0].range_m
            src = "fused"
        else:
            rng = None
            src = "camera_only"
        fused.append(
            FusedObstacle(
                label=det.label,
                conf=det.conf,
                x_norm=float(np.clip(det.cx / img_width, 0.0, 1.0)),
                range_m=rng,
                source=src,
            )
        )

    # Report radar-only obstacles even if camera sees nothing
    for idx, (pt, u, _) in enumerate(projected):
        if idx not in used_radar:
            fused.append(
                FusedObstacle(
                    label="radar_obstacle",
                    conf=1.0,
                    x_norm=float(np.clip(u / img_width, 0.0, 1.0)),
                    range_m=pt.range_m,
                    source="radar_only",
                )
            )

    return fused
