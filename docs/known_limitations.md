# Known Limitations & Data Collection Guide

## Known Limitations
1. **Research Prototype Only:** Not certified life-safety equipment (NFPA/UL/EN). Do not use in live fireground operations.
2. **No Pre-Trained Weights Included:** `models/yolo_nano_int8.onnx` is not shipped; without it, ML object detection returns `[]` while rule-based thermal hazards and radar-only obstacle detection continue operating.
3. **Thermal Saturation & Gain Switching:** Extreme temperatures can saturate the Lepton 3.5 in high-gain mode; the prototype flags `"unknown"` on saturation rather than guessing `"clear"`.
4. **Static Extrinsic Calibration:** `RadarCameraCalib` assumes a rigid mount between the IWR6843AOPEVM and PureThermal board.

## Data Collection & Labeling Guide
To train the YOLO-nano thermal detector (`src/ffnav/ml/train.py`):
- Collect radiometric `160x120` frames across smoke-filled, ambient, and hot-surface scenes.
- Label 4 classes in YOLO format: `person`, `doorway`, `stairs`, `obstacle`.
- Export to INT8 ONNX via `python -m ffnav.ml.export --weights best.pt --out models/yolo_nano_int8.onnx`.
