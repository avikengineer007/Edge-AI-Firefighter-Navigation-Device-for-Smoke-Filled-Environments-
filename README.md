# Edge-AI Firefighter Navigation Device for Smoke-Filled Environments

> **Disclaimer:** Research prototype only — **NOT** certified life-safety equipment.

Offline edge-AI navigation prototype for Raspberry Pi 5 (8 GB) combining **FLIR Lepton 3.5** (radiometric thermal), **TI IWR6843AOPEVM** (mmWave radar), and **BNO085** (IMU) with rule-based thermal hazard detection, INT8 YOLO-nano inference, sensor fusion, guidance, and prioritized haptic/audio/HUD alerts.

## Quickstart (Laptop Mock / Replay Mode)

```bash
pip install -e ".[dev]"
pytest -v
python scripts/run_replay_demo.py --scenario person --frames 10
python scripts/benchmark.py
```

## Project Structure

- `configs/default.yaml` — All thresholds (with units), sensor ports, and rate limits
- `src/ffnav/drivers/` — `Live`, `Mock`, and `Replay` drivers for Thermal, Radar, and IMU
- `src/ffnav/preprocess/` — Raw Celsius preservation + CLAHE 8-bit enhancement
- `src/ffnav/hazards/` — ML-independent fire/hot-surface/saturation rules
- `src/ffnav/ml/` — ONNX Runtime INT8 detector + `train.py`, `evaluate.py`, `export.py`
- `src/ffnav/fusion/` — Radar-to-camera projection, matching, and radar-only obstacles
- `src/ffnav/guidance/` — Left/Center/Right risk ranking + `"unknown"` fail-safe
- `src/ffnav/alerts/` — Priority/rate-limited alert manager, HUD overlay, audio, haptics
- `src/ffnav/health/` — Sensor watchdog, auto-restart, and JSONL black-box logger

See [docs/known_limitations.md](docs/known_limitations.md) for limitations and dataset collection instructions.
