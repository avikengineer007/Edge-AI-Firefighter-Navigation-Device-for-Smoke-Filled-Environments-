"""Evaluate trained YOLO-nano model on thermal validation set."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO-nano thermal model.")
    parser.add_argument("--weights", required=True, help="Path to .pt or .onnx model")
    parser.add_argument("--data", required=True, help="Path to YOLO data.yaml")
    args = parser.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    metrics = model.val(data=args.data)
    print(metrics)


if __name__ == "__main__":
    main()
