"""Fine-tune YOLOv8n on the Adventure ADAS dataset and compare before/after metrics."""

import argparse
import copy
import glob
import json
import os
import shutil
from typing import Dict
import cv2
import torch
import yaml
from ultralytics import YOLO

from safety_warning import TARGET_CLASSES
from video_utils import is_ego_mount_box


def _expand_cls_branch(cls_branch, old_nc: int, target_nc: int) -> None:
    """Expand final 1x1 conv layers of a classification branch while preserving pretrained weights."""
    for conv_seq in cls_branch:
        old_conv = conv_seq[-1]
        new_conv = torch.nn.Conv2d(old_conv.in_channels, target_nc, kernel_size=1, stride=1, bias=True)
        with torch.no_grad():
            new_conv.weight[:old_nc].copy_(old_conv.weight)
            new_conv.bias[:old_nc].copy_(old_conv.bias)
            torch.nn.init.normal_(new_conv.weight[old_nc:], mean=0.0, std=0.01)
            new_conv.bias[old_nc:].fill_(-4.5)
        conv_seq[-1] = new_conv


def prepare_base_with_yaml_classes(base_weights: str, data_yaml: str, out_dir: str) -> str:
    """Surgically expand Detect head (cv3 + one2one_cv3) if data.yaml adds new classes."""
    with open(data_yaml, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    names_raw = cfg.get("names", {})
    names = {int(k): v for k, v in names_raw.items()} if isinstance(names_raw, dict) else dict(enumerate(names_raw))
    target_nc = len(names)

    m = YOLO(base_weights)
    old_nc = int(m.model.nc)
    if old_nc >= target_nc:
        return base_weights

    model = m.model
    model.nc = target_nc
    model.yaml["nc"] = target_nc
    model.names = names
    detect = model.model[-1]
    detect.nc = target_nc
    detect.no = detect.nc + detect.reg_max * 4

    _expand_cls_branch(detect.cv3, old_nc, target_nc)
    if hasattr(detect, "one2one_cv3") and detect.one2one_cv3 is not None:
        _expand_cls_branch(detect.one2one_cv3, old_nc, target_nc)

    stem = os.path.splitext(os.path.basename(base_weights))[0]
    expanded_path = os.path.join(out_dir, f"warmstart_{stem}_{target_nc}cls.pt")
    torch.save({"model": copy.deepcopy(model).half(), "train_args": {"nc": target_nc}}, expanded_path)
    print(f"[Warm-start] Expanded {old_nc} -> {target_nc} classes preserving all existing weights: {expanded_path}")
    return expanded_path


def evaluate_domain_metrics(model_path: str, val_images_dir: str, imgsz: int = 320, conf: float = 0.30) -> Dict[str, object]:
    """Measure real road-object detections vs ego-mount false positives on val images."""
    model = YOLO(model_path)
    imgs = sorted(
        p for p in glob.glob(os.path.join(val_images_dir, "*"))
        if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    )
    ego_fp = 0
    ego_fp_frames = 0
    road_dets = 0
    class_counts: Dict[str, int] = {}

    for p in imgs:
        img = cv2.imread(p)
        if img is None:
            continue
        h, w = img.shape[:2]
        res = model.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
        frame_had_ego = False
        if res.boxes is not None:
            for box in res.boxes:
                cid = int(box.cls[0].item())
                label = model.names.get(cid, str(cid))
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                if is_ego_mount_box(x1, y1, x2, y2, w, h, label=label):
                    ego_fp += 1
                    frame_had_ego = True
                elif cid in TARGET_CLASSES:
                    road_dets += 1
                    class_counts[label] = class_counts.get(label, 0) + 1
        if frame_had_ego:
            ego_fp_frames += 1

    return {
        "val_images": len(imgs),
        "ego_false_positives": ego_fp,
        "ego_fp_frames": ego_fp_frames,
        "road_target_detections": road_dets,
        "road_class_counts": dict(sorted(class_counts.items())),
    }


def evaluate_coco_val(model_path: str, data_yaml: str, imgsz: int = 320) -> Dict[str, float]:
    """Run Ultralytics val() against the prepared validation split."""
    model = YOLO(model_path)
    metrics = model.val(data=data_yaml, imgsz=imgsz, split="val", verbose=False, plots=False)
    return {
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
    }


def main() -> None:
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    yolo26n_base = os.path.join(root_dir, "models", "pretrained", "yolo26n.pt")
    default_base = yolo26n_base if os.path.exists(yolo26n_base) else os.path.join(root_dir, "yolov8n.pt")
    default_out = (
        os.path.join(root_dir, "models", "adventure_yolo26n.pt")
        if os.path.exists(yolo26n_base)
        else os.path.join(root_dir, "models", "adventure_yolov8n.pt")
    )

    parser = argparse.ArgumentParser(description="Train YOLO26n/YOLOv8n for Adventure AI Copilot")
    parser.add_argument("--data", default=os.path.join(root_dir, "datasets", "adventure_adas", "data.yaml"))
    parser.add_argument("--base-model", default=default_base)
    parser.add_argument("--output", default=default_out)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--freeze", type=int, default=10)
    parser.add_argument("--lr0", type=float, default=0.00035)
    args = parser.parse_args()

    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}. Run src/prepare_dataset.py first.")

    val_images_dir = os.path.join(os.path.dirname(args.data), "images", "val")
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    print("[1/4] Evaluating baseline model on validation split...")
    baseline_val = evaluate_coco_val(args.base_model, args.data, imgsz=args.imgsz)
    baseline_dom = evaluate_domain_metrics(args.base_model, val_images_dir, imgsz=args.imgsz)
    print("  Baseline val:", baseline_val)
    print("  Baseline domain:", baseline_dom)

    train_init_weights = prepare_base_with_yaml_classes(
        args.base_model, args.data, os.path.dirname(args.output)
    )
    run_name = os.path.splitext(os.path.basename(args.output))[0]
    print(f"[2/4] Fine-tuning {os.path.basename(train_init_weights)} for {args.epochs} epochs (imgsz={args.imgsz})...")
    runs_dir = os.path.join(root_dir, "runs")
    model = YOLO(train_init_weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        freeze=args.freeze,
        optimizer="AdamW",
        lr0=args.lr0,
        warmup_epochs=1.0,
        cos_lr=True,
        patience=10,
        workers=0,
        mosaic=0.7,
        mixup=0.0,
        hsv_s=0.45,
        hsv_v=0.35,
        project=runs_dir,
        name=run_name,
        exist_ok=True,
        plots=True,
    )

    last_pt = os.path.join(runs_dir, run_name, "weights", "last.pt")
    best_pt = os.path.join(runs_dir, run_name, "weights", "best.pt")
    candidates = [p for p in (best_pt, last_pt) if os.path.exists(p)]
    if not candidates:
        raise FileNotFoundError(f"No trained weights found under {runs_dir}/{run_name}/weights/")

    best_score = -1.0
    chosen_pt = candidates[0]
    chosen_val: Dict[str, float] = {}
    for cand_pt in candidates:
        cval = evaluate_coco_val(cand_pt, args.data, imgsz=args.imgsz)
        # Prioritize both mAP50 and Precision to guard against false-positive drift
        score = 0.55 * cval["mAP50"] + 0.35 * cval["precision"] + 0.10 * cval["recall"]
        print(f"  Candidate {os.path.basename(cand_pt)}: {cval} (score={score:.4f})")
        if score > best_score:
            best_score = score
            chosen_pt = cand_pt
            chosen_val = cval

    shutil.copy2(chosen_pt, args.output)
    print(f"[3/4] Saved selected weights ({os.path.basename(chosen_pt)}) to: {args.output}")

    print("[4/4] Evaluating trained model on validation split...")
    trained_val = chosen_val or evaluate_coco_val(args.output, args.data, imgsz=args.imgsz)
    trained_dom = evaluate_domain_metrics(args.output, val_images_dir, imgsz=args.imgsz)
    print("  Trained val:", trained_val)
    print("  Trained domain:", trained_dom)

    report = {
        "base_model": args.base_model,
        "trained_model": args.output,
        "config": {
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "freeze": args.freeze,
            "lr0": args.lr0,
        },
        "baseline": {"val": baseline_val, "domain": baseline_dom},
        "trained": {"val": trained_val, "domain": trained_dom},
    }
    metrics_path = os.path.join(os.path.dirname(args.output), "training_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as mf:
        json.dump(report, mf, ensure_ascii=False, indent=2)
    print("Saved training report:", metrics_path)


if __name__ == "__main__":
    main()
