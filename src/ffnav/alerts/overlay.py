"""OpenCV HUD overlay for small display."""

from __future__ import annotations

import cv2
import numpy as np
from ffnav.fusion.radar_camera import FusedObstacle
from ffnav.guidance.engine import GuidanceDecision
from ffnav.hazards.rules import HazardReport


def render_overlay(
    enhanced_u8: np.ndarray,
    decision: GuidanceDecision,
    hazards: HazardReport | None,
    obstacles: list[FusedObstacle],
) -> np.ndarray:
    """Render thermal colormap + guidance banner + hazard info."""
    vis = cv2.applyColorMap(enhanced_u8, cv2.COLORMAP_INFERNO)
    vis = cv2.resize(vis, (320, 240), interpolation=cv2.INTER_NEAREST)

    color = (0, 255, 0)
    if decision.command in ("stop", "unknown"):
        color = (0, 0, 255)
    elif decision.command in ("left", "right"):
        color = (0, 200, 255)

    cv2.rectangle(vis, (0, 0), (320, 28), (0, 0, 0), -1)
    cv2.putText(vis, f"CMD: {decision.command.upper()} ({decision.reason})", (6, 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    if hazards is not None:
        cv2.putText(vis, f"Tmax: {hazards.max_temp_c:.1f}C | Obs: {len(obstacles)}", (6, 232),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return vis
