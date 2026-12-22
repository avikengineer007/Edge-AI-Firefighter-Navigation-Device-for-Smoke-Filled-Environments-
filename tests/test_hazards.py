import numpy as np
from ffnav.config import load_config
from ffnav.preprocess.thermal_prep import preprocess_thermal
from ffnav.hazards.rules import evaluate_thermal_hazards


def test_preprocess_preserves_raw_temp():
    raw = np.full((120, 160), 29815, dtype=np.uint16)  # 25.0 C
    raw[10:20, 10:20] = 37315  # 100.0 C
    prep = preprocess_thermal(raw)
    assert abs(float(prep.temp_c[0, 0]) - 25.0) < 0.05
    assert abs(float(prep.temp_c[15, 15]) - 100.0) < 0.05
    assert prep.enhanced_u8.dtype == np.uint8
    assert prep.enhanced_u8.shape == (120, 160)


def test_hazard_rules_fire_and_saturation():
    cfg = load_config("configs/default.yaml")
    # Fire scenario (~220 C)
    raw_fire = np.full((120, 160), 29815, dtype=np.uint16)
    raw_fire[40:60, 40:60] = 49315
    prep = preprocess_thermal(raw_fire)
    rep = evaluate_thermal_hazards(prep.temp_c, raw_fire, cfg)
    assert rep.fire_detected is True
    assert rep.hot_surface_detected is True
    assert rep.saturated is False

    # Saturation scenario
    raw_sat = np.full((120, 160), 65535, dtype=np.uint16)
    prep_sat = preprocess_thermal(raw_sat)
    rep_sat = evaluate_thermal_hazards(prep_sat.temp_c, raw_sat, cfg)
    assert rep_sat.saturated is True
