"""Guidance engine: zone division, risk ranking, and fail-safe 'unknown' output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from ffnav.fusion.radar_camera import FusedObstacle
from ffnav.hazards.rules import HazardReport


@dataclass(slots=True)
class GuidanceDecision:
    """Navigation command and reason."""
    command: str  # "stop", "left", "right", "clear", "unknown"
    reason: str
    risk_score: float


def compute_guidance(
    obstacles: list[FusedObstacle],
    hazards: HazardReport | None,
    sensors_healthy: bool,
    cfg: dict[str, Any],
) -> GuidanceDecision:
    """Divide view into left/center/right, rank risks, and output guidance.

    SAFETY RULE: Never report 'clear' when data is stale, missing, or uncertain.
    """
    if not sensors_healthy or hazards is None:
        return GuidanceDecision(command="unknown", reason="sensor_data_stale_or_missing", risk_score=1.0)

    if hazards.fire_detected:
        return GuidanceDecision(command="stop", reason="fire_detected", risk_score=1.0)

    if hazards.saturated:
        return GuidanceDecision(command="unknown", reason="thermal_sensor_saturated", risk_score=0.95)

    g_cfg = cfg["guidance"]
    stop_dist = float(g_cfg["stop_distance_m"])
    caution_dist = float(g_cfg["caution_distance_m"])
    left_max = float(g_cfg["left_zone_max_norm"])
    right_min = float(g_cfg["right_zone_min_norm"])

    zone_risk = {"left": 0.0, "center": 0.0, "right": 0.0}
    for obs in obstacles:
        if obs.x_norm < left_max:
            zone = "left"
        elif obs.x_norm > right_min:
            zone = "right"
        else:
            zone = "center"

        if obs.range_m is not None:
            if obs.range_m <= stop_dist:
                risk = 1.0
            elif obs.range_m <= caution_dist:
                risk = 0.6
            else:
                risk = 0.2
        else:
            risk = 0.5 * obs.conf
        zone_risk[zone] = max(zone_risk[zone], risk)

    if hazards.hot_surface_detected:
        zone_risk["center"] = max(zone_risk["center"], 0.7)

    if zone_risk["center"] >= 0.8:
        if zone_risk["left"] < 0.5 and zone_risk["left"] <= zone_risk["right"]:
            return GuidanceDecision(command="left", reason="center_blocked_left_clear", risk_score=zone_risk["center"])
        if zone_risk["right"] < 0.5:
            return GuidanceDecision(command="right", reason="center_blocked_right_clear", risk_score=zone_risk["center"])
        return GuidanceDecision(command="stop", reason="all_zones_blocked", risk_score=zone_risk["center"])

    if max(zone_risk.values()) >= 0.5:
        if zone_risk["center"] >= 0.5:
            cmd = "left" if zone_risk["left"] <= zone_risk["right"] else "right"
            return GuidanceDecision(command=cmd, reason="avoid_center_obstacle", risk_score=zone_risk["center"])
        return GuidanceDecision(command="clear", reason="side_caution_center_clear", risk_score=max(zone_risk.values()))

    return GuidanceDecision(command="clear", reason="path_clear", risk_score=0.0)
