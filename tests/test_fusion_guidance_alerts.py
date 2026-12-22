from ffnav.config import load_config
from ffnav.drivers.base import RadarPoint
from ffnav.fusion.radar_camera import Detection, RadarCameraCalib, fuse_detections_and_radar
from ffnav.guidance.engine import compute_guidance
from ffnav.hazards.rules import HazardReport
from ffnav.alerts.manager import AlertManager
from ffnav.alerts.haptics import HapticController


def test_fusion_matches_and_reports_radar_only():
    calib = RadarCameraCalib()
    det = Detection(label="person", conf=0.9, x1=70, y1=40, x2=90, y2=80)
    pts = [
        RadarPoint(x_m=0.0, y_m=1.5, z_m=0.0),
        RadarPoint(x_m=-0.5, y_m=1.5, z_m=0.0),
    ]
    fused = fuse_detections_and_radar([det], pts, calib)
    sources = {f.source for f in fused}
    assert "fused" in sources
    assert "radar_only" in sources


def test_guidance_unknown_when_unhealthy():
    cfg = load_config("configs/default.yaml")
    dec = compute_guidance([], None, sensors_healthy=False, cfg=cfg)
    assert dec.command == "unknown"


def test_guidance_stop_on_fire():
    cfg = load_config("configs/default.yaml")
    haz = HazardReport(True, True, False, 220.0, 50, 50, 0.0, "high")
    dec = compute_guidance([], haz, sensors_healthy=True, cfg=cfg)
    assert dec.command == "stop"


def test_alert_rate_limiting_and_haptics():
    cfg = load_config("configs/default.yaml")
    mgr = AlertManager(cfg)
    haz = HazardReport(True, True, False, 220.0, 50, 50, 0.0, "high")
    dec = compute_guidance([], haz, sensors_healthy=True, cfg=cfg)
    assert mgr.should_emit(dec, now_s=1.0) is not None
    assert mgr.should_emit(dec, now_s=1.1) is None
    assert mgr.should_emit(dec, now_s=1.6) is not None

    hap = HapticController(mock=True)
    assert hap.pulse("left") == (0.8, 0.0)
    assert hap.pulse("stop") == (1.0, 1.0)
