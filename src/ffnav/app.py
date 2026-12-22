"""Main offline runtime pipeline for the Edge-AI Firefighter Navigation Device."""

from __future__ import annotations

import time
from typing import Any
from ffnav.alerts.haptics import AudioCuePlayer, HapticController
from ffnav.alerts.manager import AlertManager
from ffnav.alerts.overlay import render_overlay
from ffnav.config import load_config
from ffnav.drivers.base import SensorDriver
from ffnav.drivers.imu import LiveImuDriver, MockImuDriver
from ffnav.drivers.radar import LiveRadarDriver, MockRadarDriver
from ffnav.drivers.thermal import LiveThermalDriver, MockThermalDriver
from ffnav.fusion.radar_camera import RadarCameraCalib, fuse_detections_and_radar
from ffnav.guidance.engine import GuidanceDecision, compute_guidance
from ffnav.hazards.rules import evaluate_thermal_hazards
from ffnav.health.blackbox import BlackBoxLogger
from ffnav.health.watchdog import SensorWatchdog
from ffnav.ml.detector import ThermalDetector
from ffnav.preprocess.thermal_prep import preprocess_thermal


class FirefighterNavApp:
    """Orchestrates sensors, hazard rules, ML, fusion, guidance, alerts, and health."""

    def __init__(
        self,
        cfg: dict[str, Any],
        thermal: SensorDriver | None = None,
        radar: SensorDriver | None = None,
        imu: SensorDriver | None = None,
    ) -> None:
        self.cfg = cfg
        mode = cfg["system"]["mode"]
        if thermal is not None:
            self.thermal = thermal
        elif mode == "live":
            t = cfg["sensors"]["thermal"]
            self.thermal = LiveThermalDriver(t["device_index"], t["width_px"], t["height_px"])
        else:
            self.thermal = MockThermalDriver()

        if radar is not None:
            self.radar = radar
        elif mode == "live":
            r = cfg["sensors"]["radar"]
            self.radar = LiveRadarDriver(r["data_port"], r["data_baud"])
        else:
            self.radar = MockRadarDriver()

        if imu is not None:
            self.imu = imu
        elif mode == "live":
            i = cfg["sensors"]["imu"]
            self.imu = LiveImuDriver(i["i2c_bus"], i["i2c_addr"])
        else:
            self.imu = MockImuDriver()

        self.detector = ThermalDetector(cfg)
        self.calib = RadarCameraCalib.from_yaml(cfg["fusion"]["calibration_file"])
        self.alerts = AlertManager(cfg)
        self.audio = AudioCuePlayer(enabled=cfg["alerts"]["audio"]["enabled"])
        self.haptics = HapticController(
            cfg["alerts"]["haptics"]["left_gpio_pin"],
            cfg["alerts"]["haptics"]["right_gpio_pin"],
            mock=(mode != "live"),
        )
        self.watchdog = SensorWatchdog(
            timeouts_s={
                "thermal": cfg["sensors"]["thermal"]["timeout_ms"] / 1000.0,
                "radar": cfg["sensors"]["radar"]["timeout_ms"] / 1000.0,
                "imu": cfg["sensors"]["imu"]["timeout_ms"] / 1000.0,
            },
            max_failures=cfg["health"]["max_consecutive_failures"],
        )
        self.blackbox = BlackBoxLogger(
            cfg["system"]["blackbox_dir"],
            cfg["system"]["blackbox_max_bytes"],
        )

    def start(self) -> None:
        self.thermal.open()
        self.radar.open()
        self.imu.open()
        self.blackbox.log("system_start", {"mode": self.cfg["system"]["mode"]})

    def stop(self) -> None:
        self.thermal.close()
        self.radar.close()
        self.imu.close()
        self.blackbox.log("system_stop", {})

    def _restart_sensor(self, name: str) -> None:
        drv = getattr(self, name, None)
        if drv is not None:
            try:
                drv.close()
                drv.open()
                self.blackbox.log("sensor_restarted", {"sensor": name})
            except Exception as exc:
                self.blackbox.log("sensor_restart_failed", {"sensor": name, "error": str(exc)})

    def step(self, render: bool = False) -> tuple[GuidanceDecision, float, Any]:
        """Run one end-to-end cycle. Returns (decision, latency_ms, optional_overlay_img)."""
        t0 = time.perf_counter()
        now = time.monotonic()

        t_frame = self.thermal.read()
        if t_frame is not None:
            self.watchdog.heartbeat("thermal", now)
        r_frame = self.radar.read()
        if r_frame is not None:
            self.watchdog.heartbeat("radar", now)
        i_sample = self.imu.read()
        if i_sample is not None:
            self.watchdog.heartbeat("imu", now)

        healthy, timed_out = self.watchdog.check(now, restart_cb=self._restart_sensor)

        if t_frame is None:
            dec = compute_guidance([], None, sensors_healthy=False, cfg=self.cfg)
            self.blackbox.log("fault", {"timed_out": timed_out, "cmd": dec.command})
            return dec, (time.perf_counter() - t0) * 1000.0, None

        prep = preprocess_thermal(t_frame.raw_u16, unit=self.cfg["sensors"]["thermal"]["raw_unit"])
        hazards = evaluate_thermal_hazards(prep.temp_c, t_frame.raw_u16, self.cfg, t_frame.gain_mode)
        dets = self.detector.detect(prep.enhanced_u8)
        pts = r_frame.points if r_frame is not None else []
        fused = fuse_detections_and_radar(
            dets,
            pts,
            self.calib,
            img_width=self.cfg["sensors"]["thermal"]["width_px"],
            img_height=self.cfg["sensors"]["thermal"]["height_px"],
            match_max_px_dist=self.cfg["fusion"]["match_max_px_dist"],
        )
        dec = compute_guidance(fused, hazards, sensors_healthy=healthy, cfg=self.cfg)

        ev = self.alerts.should_emit(dec, now_s=now)
        if ev is not None:
            self.audio.play(ev.command)
            self.haptics.pulse(ev.command)

        vis = render_overlay(prep.enhanced_u8, dec, hazards, fused) if render else None
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.blackbox.log("step", {"cmd": dec.command, "reason": dec.reason, "latency_ms": round(latency_ms, 2)})
        return dec, latency_ms, vis


def main() -> None:
    cfg = load_config("configs/default.yaml")
    app = FirefighterNavApp(cfg)
    app.start()
    try:
        for _ in range(10):
            dec, lat, _ = app.step(render=False)
            print(f"cmd={dec.command} reason={dec.reason} latency_ms={lat:.2f}")
    finally:
        app.stop()


if __name__ == "__main__":
    main()
