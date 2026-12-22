"""Export YOLO-nano to ONNX and quantize to INT8."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and INT8-quantize thermal model.")
    parser.add_argument("--weights", required=True, help="Path to trained .pt weights")
    parser.add_argument("--out", default="models/yolo_nano_int8.onnx")
    parser.add_argument("--imgsz", type=int, default=160)
    args = parser.parse_args()

    from ultralytics import YOLO
    from onnxruntime.quantization import quantize_dynamic, QuantType

    model = YOLO(args.weights)
    onnx_path = model.export(format="onnx", imgsz=args.imgsz, simplify=True)
    quantize_dynamic(str(onnx_path), args.out, weight_type=QuantType.QUInt8)
    print(f"Exported INT8 ONNX model to {args.out}")


if __name__ == "__main__":
    main()
