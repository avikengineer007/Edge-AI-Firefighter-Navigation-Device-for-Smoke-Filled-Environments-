import numpy as np
from ffnav.config import load_config
from ffnav.ml.detector import ThermalDetector


def test_detector_graceful_fallback_when_model_missing():
    cfg = load_config("configs/default.yaml")
    cfg["ml"]["model_path"] = "models/nonexistent_model.onnx"
    det = ThermalDetector(cfg)
    assert det.available is False
    img = np.zeros((120, 160), dtype=np.uint8)
    assert det.detect(img) == []
