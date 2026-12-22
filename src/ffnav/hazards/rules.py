"""Rule-based thermal hazard detection (independent of ML model)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np


@dataclass(slots=True)
class HazardReport:
    """Output of rule-based thermal hazard evaluation."""
    fire_detected: bool
    hot_surface_detected: bool
    saturated: bool
    max_temp_c: float
    fire_pixel_count: int
    hot_pixel_count: int
    saturation_ratio: float
    gain_mode: str


def evaluate_thermal_hazards(
    temp_c: np.ndarray,
    raw_u16: np.ndarray,
    cfg: dict[str, Any],
    gain_mode: str = "high",
) -> HazardReport:
    """Evaluate fire, hot surface, and sensor saturation rules."""
    h_cfg = cfg["hazards"]
    t_cfg = cfg["sensors"]["thermal"]

    hot_thresh = float(h_cfg["hot_surface_c"])
    fire_thresh = float(h_cfg["fire_temp_c"])
    min_pixels = int(h_cfg["min_hot_pixels"])
    sat_max = int(t_cfg["saturation_raw_max"])
    sat_warn_ratio = float(h_cfg["saturation_warn_ratio"])

    fire_count = int(np.count_nonzero(temp_c >= fire_thresh))
    hot_count = int(np.count_nonzero(temp_c >= hot_thresh))
    sat_count = int(np.count_nonzero(raw_u16 >= sat_max))
    sat_ratio = sat_count / float(raw_u16.size)

    return HazardReport(
        fire_detected=fire_count >= min_pixels,
        hot_surface_detected=hot_count >= min_pixels,
        saturated=sat_ratio >= sat_warn_ratio,
        max_temp_c=float(np.max(temp_c)),
        fire_pixel_count=fire_count,
        hot_pixel_count=hot_count,
        saturation_ratio=sat_ratio,
        gain_mode=gain_mode,
    )
