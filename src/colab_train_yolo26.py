"""One-command GPU/Colab/Kaggle training + ONNX export runner for YOLO26n/s (81 classes)."""

import argparse
import os
import subprocess
import sys


def main() -> None:
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="Train YOLO26n/s 81-class ADAS model on GPU/Colab and export ONNX")
    parser.add_argument("--arch", choices=("yolo26n", "yolo26s"), default="yolo26n")
    parser.add_argument("--imgsz", type=int, default=416, help="416 or 640 recommended on GPU")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--freeze", type=int, default=8)
    parser.add_argument("--lr0", type=float, default=0.0005)
    parser.add_argument("--data", default=os.path.join(root_dir, "datasets", "adventure_adas", "data.yaml"))
    parser.add_argument("--sync-android", action="store_true")
    args = parser.parse_args()

    base_pt = os.path.join(root_dir, "models", "pretrained", f"{args.arch}.pt")
    if not os.path.exists(base_pt):
        base_pt = f"{args.arch}.pt"
    out_pt = os.path.join(root_dir, "models", f"adventure_{args.arch}.pt")
    out_onnx = os.path.join(root_dir, "models", f"adventure_{args.arch}.onnx")

    train_cmd = [
        sys.executable,
        os.path.join(root_dir, "src", "train_yolo.py"),
        "--data", args.data,
        "--base-model", base_pt,
        "--output", out_pt,
        "--epochs", str(args.epochs),
        "--imgsz", str(args.imgsz),
        "--batch", str(args.batch),
        "--freeze", str(args.freeze),
        "--lr0", str(args.lr0),
    ]
    print("[1/2] Running:", " ".join(train_cmd))
    subprocess.run(train_cmd, check=True)

    export_cmd = [
        sys.executable,
        os.path.join(root_dir, "src", "export_mobile.py"),
        "--weights", out_pt,
        "--output", out_onnx,
        "--imgsz", str(args.imgsz),
    ]
    if args.sync_android:
        export_cmd.append("--sync-android")
    print("[2/2] Running:", " ".join(export_cmd))
    subprocess.run(export_cmd, check=True)


if __name__ == "__main__":
    main()
