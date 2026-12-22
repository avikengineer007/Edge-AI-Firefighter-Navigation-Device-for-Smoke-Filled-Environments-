"""YOLO-nano training script for thermal classes (person, doorway, stairs, obstacle)."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO-nano on labeled thermal dataset.")
    parser.add_argument("--data", required=True, help="Path to YOLO data.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=160)
    parser.add_argument("--weights", default="yolo11n.pt")
    args = parser.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
