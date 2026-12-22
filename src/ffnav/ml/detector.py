"""ONNX Runtime / HailoRT detector wrapper with graceful fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import cv2
import numpy as np
from ffnav.fusion.radar_camera import Detection


class ThermalDetector:
    """Runs YOLO-nano class INT8 ONNX model on contrast-enhanced thermal frames."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        m_cfg = cfg["ml"]
        self.model_path = Path(m_cfg["model_path"])
        self.input_w = int(m_cfg["input_width_px"])
        self.input_h = int(m_cfg["input_height_px"])
        self.conf_thresh = float(m_cfg["conf_threshold"])
        self.classes: list[str] = list(m_cfg["classes"])
        self._session: Any = None
        self.available = False

        if self.model_path.exists():
            import onnxruntime as ort
            self._session = ort.InferenceSession(
                str(self.model_path),
                providers=["CPUExecutionProvider"],
            )
            self.available = True

    def detect(self, enhanced_u8: np.ndarray) -> list[Detection]:
        """Run inference; returns [] if model is unavailable."""
        if not self.available or self._session is None:
            return []
        rgb = cv2.cvtColor(enhanced_u8, cv2.COLOR_GRAY2RGB)
        resized = cv2.resize(rgb, (self.input_w, self.input_h))
        inp = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        input_name = self._session.get_inputs()[0].name
        outputs = self._session.run(None, {input_name: inp})
        return self._parse_outputs(outputs, enhanced_u8.shape[1], enhanced_u8.shape[0])

    def _parse_outputs(self, outputs: list[np.ndarray], orig_w: int, orig_h: int) -> list[Detection]:
        """Parse standard [1, N, 6] (x1, y1, x2, y2, conf, cls_id) or empty."""
        if not outputs:
            return []
        arr = np.asarray(outputs[0])
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] < 6:
            return []
        dets: list[Detection] = []
        sx = orig_w / float(self.input_w)
        sy = orig_h / float(self.input_h)
        for row in arr:
            conf = float(row[4])
            if conf < self.conf_thresh:
                continue
            cls_id = int(row[5])
            label = self.classes[cls_id] if 0 <= cls_id < len(self.classes) else "obstacle"
            dets.append(
                Detection(
                    label=label,
                    conf=conf,
                    x1=float(row[0] * sx),
                    y1=float(row[1] * sy),
                    x2=float(row[2] * sx),
                    y2=float(row[3] * sy),
                )
            )
        return dets
