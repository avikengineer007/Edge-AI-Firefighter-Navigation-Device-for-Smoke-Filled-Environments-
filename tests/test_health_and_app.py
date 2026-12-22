from ffnav.config import load_config
from ffnav.app import FirefighterNavApp
from ffnav.drivers.thermal import MockThermalDriver
from ffnav.drivers.radar import MockRadarDriver
from ffnav.health.watchdog import SensorWatchdog


def test_watchdog_timeout_and_restart():
    restarted = []
    wd = SensorWatchdog({"thermal": 0.1}, max_failures=2)
    wd.heartbeat("thermal", now_s=1.0)
    ok, _ = wd.check(now_s=1.05)
    assert ok is True
    ok, to = wd.check(now_s=1.2, restart_cb=restarted.append)
    assert ok is False and "thermal" in to
    wd.check(now_s=1.3, restart_cb=restarted.append)
    assert restarted == ["thermal"]


def test_app_end_to_end_mock(tmp_path):
    cfg = load_config("configs/default.yaml")
    cfg["system"]["blackbox_dir"] = str(tmp_path / "bb")
    app = FirefighterNavApp(
        cfg,
        thermal=MockThermalDriver(scenario="fire"),
        radar=MockRadarDriver(scenario="close_obstacle"),
    )
    app.start()
    dec, lat_ms, vis = app.step(render=True)
    app.stop()
    assert dec.command == "stop"
    assert lat_ms < 250.0
    assert vis is not None and vis.shape == (240, 320, 3)
