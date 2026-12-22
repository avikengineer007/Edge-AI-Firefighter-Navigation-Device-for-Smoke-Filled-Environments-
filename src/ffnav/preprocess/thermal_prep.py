"""Thermal preprocessing: preserve raw temperature and generate contrast-enhanced 8-bit image."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(slots=True)
class PreprocessedThermal:
    """Holds both radiometric temperature (°C) and 8-bit contrast-enhanced image."""
    temp_c: np.ndarray       # float32, shape (H, W)
    enhanced_u8: np.ndarray  # uint8, shape (H, W)


def raw_to_celsius(raw_u16: np.ndarray, unit: str = "centi_kelvin") -> np.ndarray:
    """Convert raw radiometric uint16 values to degrees Celsius."""
    if unit == "centi_kelvin":
        return (raw_u16.astype(np.float32) / 100.0) - 273.15
    raise ValueError(f"Unsupported thermal raw_unit: {unit}")


def preprocess_thermal(raw_u16: np.ndarray, unit: str = "centi_kelvin") -> PreprocessedThermal:
    """Preserve raw temperature in Celsius and create CLAHE-enhanced 8-bit image."""
    temp_c = raw_to_celsius(raw_u16, unit=unit)
    lo = float(np.percentile(temp_c, 2))
    hi = float(np.percentile(temp_c, 98))
    if hi - lo < 1e-3:
        norm = np.zeros_like(temp_c, dtype=np.uint8)
    else:
        scaled = np.clip((temp_c - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        norm = clahe.apply(scaled)
    return PreprocessedThermal(temp_c=temp_c, enhanced_u8=norm)
