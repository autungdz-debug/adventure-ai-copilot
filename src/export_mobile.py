"""Export trained YOLO detector plus auxiliary Semantic & Depth ONNX models for Android."""

import argparse
import os
import shutil
import time
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO


def export_and_verify(
    weights_path: str,
    onnx_out: str,
    imgsz: int = 320,
    sync_android_path: str = "",
    end2end: bool = False,
) -> None:
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    model = YOLO(weights_path)
    export_kwargs = {"format": "onnx", "imgsz": imgsz, "opset": 12, "simplify": True, "dynamic": False}
    if end2end:
        export_kwargs["end2end"] = True
    exported = model.export(**export_kwargs)
    os.makedirs(os.path.dirname(onnx_out), exist_ok=True)
    if os.path.abspath(exported) != os.path.abspath(onnx_out):
        shutil.move(exported, onnx_out)

    sess = ort.InferenceSession(onnx_out, providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()[0]
    out_meta = sess.get_outputs()[0]
    dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)

    t0 = time.perf_counter()
    outputs = sess.run(None, {in_meta.name: dummy})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"Exported ONNX: {onnx_out} ({os.path.getsize(onnx_out) / (1024 * 1024):.2f} MB)")
    print(f"Input:  {in_meta.name} {in_meta.shape} {in_meta.type}")
    print(f"Output: {out_meta.name} {outputs[0].shape} {out_meta.type}")
    print(f"CPU ONNX inference check: {elapsed_ms:.1f} ms")

    if sync_android_path:
        os.makedirs(os.path.dirname(sync_android_path), exist_ok=True)
        shutil.copy2(onnx_out, sync_android_path)
        print(f"Synced Android asset: {sync_android_path}")


def main() -> None:
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    yolo26_pt = os.path.join(root_dir, "models", "adventure_yolo26n.pt")
    yolov8_pt = os.path.join(root_dir, "models", "adventure_yolov8n.pt")
    default_weights = yolo26_pt if os.path.exists(yolo26_pt) else yolov8_pt
    default_onnx = (
        os.path.join(root_dir, "models", "adventure_yolo26n.onnx")
        if os.path.exists(yolo26_pt)
        else os.path.join(root_dir, "models", "adventure_yolov8n.onnx")
    )

    parser = argparse.ArgumentParser(description="Export YOLO detector, semantic, and depth ONNX for Android")
    parser.add_argument("--weights", default=default_weights)
    parser.add_argument("--output", default=default_onnx)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--aux-imgsz", type=int, default=384)
    parser.add_argument("--end2end", action="store_true", help="Export YOLO26 detector with end2end=True (NMS-free [1, N, 6])")
    parser.add_argument("--skip-aux", action="store_true", help="Skip exporting auxiliary Depth ONNX model")
    parser.add_argument(
        "--with-sem",
        action="store_true",
        help="Also export and sync yolo26n_sem.onnx (opt-in; keeps Android APK size bounded by default)",
    )
    parser.add_argument(
        "--sync-android",
        action="store_true",
        help="Copy exported ONNX models into android-app/app/src/main/assets/",
    )
    args = parser.parse_args()

    assets_dir = os.path.join(root_dir, "android-app", "app", "src", "main", "assets")
    asset_filename = "yolo26n.onnx" if "yolo26" in os.path.basename(args.weights).lower() else "yolov8n.onnx"
    android_asset = os.path.join(assets_dir, asset_filename) if args.sync_android else ""
    export_and_verify(
        args.weights,
        args.output,
        imgsz=args.imgsz,
        sync_android_path=android_asset,
        end2end=args.end2end,
    )

    if not args.skip_aux:
        aux_specs = [("yolo26n-depth.pt", "yolo26n_depth.onnx")]
        if args.with_sem:
            aux_specs.append(("yolo26n-sem.pt", "yolo26n_sem.onnx"))
        for pt_name, onnx_name in aux_specs:
            pt_path = os.path.join(root_dir, "models", "pretrained", pt_name)
            if os.path.exists(pt_path):
                out_path = os.path.join(root_dir, "models", onnx_name)
                sync_path = os.path.join(assets_dir, onnx_name) if args.sync_android else ""
                export_and_verify(pt_path, out_path, imgsz=args.aux_imgsz, sync_android_path=sync_path)


if __name__ == "__main__":
    main()
