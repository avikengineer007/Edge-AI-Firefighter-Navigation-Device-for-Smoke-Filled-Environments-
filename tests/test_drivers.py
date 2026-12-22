import json
import struct
import numpy as np
from ffnav.drivers.thermal import MockThermalDriver, ReplayThermalDriver
from ffnav.drivers.radar import MAGIC_WORD, MockRadarDriver, ReplayRadarDriver, parse_ti_tlv_packet
from ffnav.drivers.imu import MockImuDriver, ReplayImuDriver


def test_mock_thermal_driver():
    drv = MockThermalDriver(scenario="person")
    drv.open()
    frame = drv.read()
    assert frame is not None
    assert frame.raw_u16.shape == (120, 160)
    assert frame.raw_u16.dtype == np.uint16
    drv.close()
    assert drv.read() is None


def test_replay_thermal_driver(tmp_path):
    arr = np.full((2, 120, 160), 30000, dtype=np.uint16)
    p = tmp_path / "thermal.npy"
    np.save(p, arr)
    drv = ReplayThermalDriver(p)
    drv.open()
    assert drv.read() is not None
    assert drv.read() is not None
    assert drv.read() is None
    drv.close()


def test_mock_and_replay_radar(tmp_path):
    drv = MockRadarDriver(scenario="close_obstacle")
    drv.open()
    f = drv.read()
    assert f is not None and len(f.points) == 2
    assert f.points[0].range_m < 1.0
    drv.close()

    p = tmp_path / "radar.jsonl"
    p.write_text(json.dumps({"points": [{"x_m": 0.1, "y_m": 1.2, "z_m": 0.0, "doppler_mps": 0.0}]}) + "\n")
    rdrv = ReplayRadarDriver(p)
    rdrv.open()
    rf = rdrv.read()
    assert rf is not None and len(rf.points) == 1
    assert rdrv.read() is None


def test_parse_ti_tlv_packet():
    pt_bytes = struct.pack("<4f", 0.5, 1.5, 0.0, 0.1)
    tlv_hdr = struct.pack("<2I", 1, len(pt_bytes))
    total_len = 40 + len(tlv_hdr) + len(pt_bytes)
    hdr = struct.pack("<8s8I", MAGIC_WORD, 1, total_len, 0x6843, 1, 100, 1, 1, 0)
    pts = parse_ti_tlv_packet(hdr + tlv_hdr + pt_bytes)
    assert len(pts) == 1
    assert abs(pts[0].x_m - 0.5) < 1e-5
    assert abs(pts[0].y_m - 1.5) < 1e-5


def test_mock_and_replay_imu(tmp_path):
    drv = MockImuDriver()
    drv.open()
    s = drv.read()
    assert s is not None and s.roll_deg == 0.0
    drv.close()

    p = tmp_path / "imu.jsonl"
    p.write_text(json.dumps({"roll_deg": 1.5, "pitch_deg": -2.0, "yaw_deg": 45.0}) + "\n")
    rdrv = ReplayImuDriver(p)
    rdrv.open()
    rs = rdrv.read()
    assert rs is not None and rs.yaw_deg == 45.0
