"""Calibration tool: compute/save radar-to-thermal camera extrinsic/intrinsic YAML."""

from __future__ import annotations

import argparse
from pathlib import Path
import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Save radar-to-thermal calibration YAML.")
    parser.add_argument("--out", default="configs/calibration.yaml")
    parser.add_argument("--fx", type=float, default=140.0)
    parser.add_argument("--fy", type=float, default=140.0)
    parser.add_argument("--cx", type=float, default=80.0)
    parser.add_argument("--cy", type=float, default=60.0)
    parser.add_argument("--tx", type=float, default=0.0, help="Radar-to-camera X offset (m)")
    parser.add_argument("--ty", type=float, default=0.0, help="Radar-to-camera Y offset (m)")
    parser.add_argument("--tz", type=float, default=0.0, help="Radar-to-camera Z offset (m)")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "fx": args.fx,
        "fy": args.fy,
        "cx": args.cx,
        "cy": args.cy,
        "tx_m": args.tx,
        "ty_m": args.ty,
        "tz_m": args.tz,
    }
    out_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print(f"Saved calibration to {out_path}")


if __name__ == "__main__":
    main()
