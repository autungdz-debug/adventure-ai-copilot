"""Merge public road/fog datasets (BDD100K, Foggy Cityscapes, Roboflow VN) into 81-class Adventure ADAS."""

import argparse
import glob
import json
import os
import random
import shutil
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import yaml

from ai_verifiers import SemanticRoadVerifier, iou_xyxy
from prepare_dataset import IMAGE_EXTS, ROAD_OBSTACLE_ID, ROAD_OBSTACLE_NAME


# Canonical mapping from common public dataset class names -> 81-class Adventure ADAS IDs
PUBLIC_TO_81_MAP: Dict[str, int] = {
    "person": 0,
    "pedestrian": 0,
    "rider": 0,
    "walker": 0,
    "nguoi": 0,
    "bicycle": 1,
    "bike": 1,
    "xe_dap": 1,
    "car": 2,
    "oto": 2,
    "xe_con": 2,
    "sedan": 2,
    "suv": 2,
    "taxi": 2,
    "motorcycle": 3,
    "motorbike": 3,
    "scooter": 3,
    "xe_may": 3,
    "bus": 5,
    "xe_buyt": 5,
    "train": 6,
    "truck": 7,
    "xe_tai": 7,
    "pickup": 7,
    "traffic light": 9,
    "traffic_light": 9,
    "den_giao_thong": 9,
    "stop sign": 11,
    "stop_sign": 11,
    "traffic sign": 11,
    "traffic_sign": 11,
    "bien_bao": 11,
    "cat": 15,
    "dog": 16,
    "horse": 17,
    "sheep": 18,
    "cow": 19,
    "road_obstacle": ROAD_OBSTACLE_ID,
    "obstacle": ROAD_OBSTACLE_ID,
    "pothole": ROAD_OBSTACLE_ID,
    "o_ga": ROAD_OBSTACLE_ID,
    "barrier": ROAD_OBSTACLE_ID,
    "cone": ROAD_OBSTACLE_ID,
    "traffic_cone": ROAD_OBSTACLE_ID,
    "coc_tieu": ROAD_OBSTACLE_ID,
    "debris": ROAD_OBSTACLE_ID,
    "rock": ROAD_OBSTACLE_ID,
    "vat_can": ROAD_OBSTACLE_ID,
}


def apply_synthetic_fog(bgr: np.ndarray, density: float = 0.55) -> np.ndarray:
    """Apply atmospheric scattering haze (depth-graded top-to-bottom) preserving exact bounding boxes."""
    h, w = bgr.shape[:2]
    y_grad = np.linspace(1.0, 0.28, h, dtype=np.float32)[:, None]
    transmission = np.exp(-density * (1.25 * y_grad))
    transmission = np.clip(transmission, 0.22, 0.92)[..., None]
    airlight = np.array([218.0, 222.0, 226.0], dtype=np.float32).reshape(1, 1, 3)
    fogged = bgr.astype(np.float32) * transmission + airlight * (1.0 - transmission)
    return np.clip(fogged, 0, 255).astype(np.uint8)


def _load_source_names(src_dir: str) -> Dict[int, str]:
    yaml_candidates = glob.glob(os.path.join(src_dir, "*.yaml")) + glob.glob(os.path.join(src_dir, "*.yml"))
    for yp in yaml_candidates:
        with open(yp, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        raw = data.get("names")
        if isinstance(raw, dict):
            return {int(k): str(v) for k, v in raw.items()}
        if isinstance(raw, list):
            return {i: str(v) for i, v in enumerate(raw)}
    return {}


def _map_yolo_label_file(
    txt_path: str,
    src_names: Dict[int, str],
    img_w: int,
    img_h: int,
) -> List[Tuple[int, float, float, float, float]]:
    mapped: List[Tuple[int, float, float, float, float]] = []
    if not os.path.exists(txt_path):
        return mapped
    with open(txt_path, encoding="utf-8-sig") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            raw_id = int(float(parts[0]))
            cx, cy, bw, bh = [float(x) for x in parts[1:5]]
            raw_name = src_names.get(raw_id, "").strip().lower()
            target_id: Optional[int] = None
            if raw_name in PUBLIC_TO_81_MAP:
                target_id = PUBLIC_TO_81_MAP[raw_name]
            elif not src_names and 0 <= raw_id <= ROAD_OBSTACLE_ID:
                target_id = raw_id
            if target_id is None:
                continue
            if bw <= 0.0 or bh <= 0.0:
                continue
            if (bw * img_w) < 6 or (bh * img_h) < 6:
                continue
            mapped.append((target_id, cx, cy, bw, bh))
    return mapped


def _yolo_to_xyxy(box: Tuple[int, float, float, float, float], w: int, h: int) -> Tuple[int, int, int, int]:
    _, cx, cy, bw, bh = box
    x1 = int(max(0, round((cx - bw * 0.5) * w)))
    y1 = int(max(0, round((cy - bh * 0.5) * h)))
    x2 = int(min(w, round((cx + bw * 0.5) * w)))
    y2 = int(min(h, round((cy + bh * 0.5) * h)))
    return x1, y1, x2, y2


def merge_public_yolo_dataset(
    src_dir: str,
    target_dataset_dir: str,
    tag: str = "pub",
    teacher_model_path: str = "",
    sem_model_path: str = "",
    val_ratio: float = 0.15,
    fog_aug_ratio: float = 0.25,
    max_images: int = 0,
    seed: int = 42,
) -> Dict[str, int]:
    """
    Import a public YOLO dataset into `target_dataset_dir` (81-class Adventure ADAS):
    - Maps public classes -> 81-class COCO + road_obstacle
    - Optional teacher completion prevents missing COCO classes from acting as false-negative background
    - Optional synthetic fog augmentation boosts foggy-road robustness
    """
    if not os.path.isdir(src_dir):
        raise FileNotFoundError(f"Public dataset folder not found: {src_dir}")

    src_names = _load_source_names(src_dir)
    img_paths = sorted(
        p for p in glob.glob(os.path.join(src_dir, "**", "*"), recursive=True)
        if p.lower().endswith(IMAGE_EXTS)
    )
    if max_images > 0 and len(img_paths) > max_images:
        rng = random.Random(seed)
        img_paths = sorted(rng.sample(img_paths, max_images))

    teacher = None
    if teacher_model_path and os.path.exists(teacher_model_path):
        from ultralytics import YOLO
        teacher = YOLO(teacher_model_path)

    sem_verifier = None
    if sem_model_path and os.path.exists(sem_model_path):
        sem_verifier = SemanticRoadVerifier(sem_model_path)

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        os.makedirs(os.path.join(target_dataset_dir, sub), exist_ok=True)

    rng = random.Random(seed)
    stats = {"imported_train": 0, "imported_val": 0, "fog_augmented": 0, "gt_boxes": 0, "teacher_filled_boxes": 0}

    for idx, img_p in enumerate(img_paths):
        img = cv2.imread(img_p)
        if img is None:
            continue
        h, w = img.shape[:2]

        # Resolve paired label path (same folder or parallel labels/ folder)
        stem = os.path.splitext(os.path.basename(img_p))[0]
        cand_txt_1 = os.path.splitext(img_p)[0] + ".txt"
        cand_txt_2 = img_p.replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")
        cand_txt_2 = os.path.splitext(cand_txt_2)[0] + ".txt"
        txt_path = cand_txt_1 if os.path.exists(cand_txt_1) else cand_txt_2

        gt_boxes = _map_yolo_label_file(txt_path, src_names, w, h)
        gt_xyxy = [_yolo_to_xyxy(b, w, h) for b in gt_boxes]
        final_boxes = list(gt_boxes)
        stats["gt_boxes"] += len(gt_boxes)

        if teacher is not None:
            sem_mask = sem_verifier.predict_mask(img) if sem_verifier is not None else None
            res = teacher.predict(img, imgsz=640, conf=0.42, verbose=False)[0]
            if res.boxes is not None:
                for b in res.boxes:
                    cid = int(b.cls[0].item())
                    if cid >= ROAD_OBSTACLE_ID:
                        continue
                    x1, y1, x2, y2 = [int(round(v)) for v in b.xyxy[0].tolist()]
                    if sem_verifier is not None and sem_mask is not None:
                        lbl = teacher.names.get(cid, str(cid))
                        b_conf = float(b.conf[0].item())
                        valid_sem, _ = sem_verifier.verify_box(
                            sem_mask, x1, y1, x2, y2, lbl, b_conf, frame_w=w, frame_h=h
                        )
                        if not valid_sem:
                            continue
                    if any(iou_xyxy((x1, y1, x2, y2), gb) >= 0.35 for gb in gt_xyxy):
                        continue
                    cx = ((x1 + x2) * 0.5) / w
                    cy = ((y1 + y2) * 0.5) / h
                    bw = (x2 - x1) / w
                    bh = (y2 - y1) / h
                    if bw > 0.008 and bh > 0.008:
                        final_boxes.append((cid, cx, cy, bw, bh))
                        stats["teacher_filled_boxes"] += 1

        # Respect explicit val/test folder structure if present, else random split
        lower_p = img_p.lower()
        if f"{os.sep}val{os.sep}" in lower_p or f"{os.sep}valid{os.sep}" in lower_p:
            split = "val"
        elif f"{os.sep}train{os.sep}" in lower_p:
            split = "train"
        else:
            split = "val" if rng.random() < val_ratio else "train"

        out_name = f"{tag}_{idx:05d}_{stem[:20]}"
        out_img = os.path.join(target_dataset_dir, "images", split, f"{out_name}.jpg")
        out_lbl = os.path.join(target_dataset_dir, "labels", split, f"{out_name}.txt")
        cv2.imwrite(out_img, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(out_lbl, "w", encoding="utf-8") as f:
            for cid, cx, cy, bw, bh in final_boxes:
                f.write(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

        if split == "train":
            stats["imported_train"] += 1
            if fog_aug_ratio > 0.0 and rng.random() < fog_aug_ratio and final_boxes:
                fog_img = apply_synthetic_fog(img, density=rng.uniform(0.42, 0.72))
                fog_out_img = os.path.join(target_dataset_dir, "images", "train", f"{out_name}_fog.jpg")
                fog_out_lbl = os.path.join(target_dataset_dir, "labels", "train", f"{out_name}_fog.txt")
                cv2.imwrite(fog_out_img, fog_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                shutil.copy2(out_lbl, fog_out_lbl)
                stats["fog_augmented"] += 1
        else:
            stats["imported_val"] += 1

    return stats


def main() -> None:
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="Merge public YOLO datasets (BDD100K/Foggy/Roboflow VN) into 81-class ADAS")
    parser.add_argument("--source", required=True, help="Folder containing downloaded public YOLO dataset")
    parser.add_argument("--tag", default="public_vn", help="Short prefix tag for imported files")
    parser.add_argument("--target", default=os.path.join(root_dir, "datasets", "adventure_adas"))
    parser.add_argument("--teacher", default=os.path.join(root_dir, "models", "pretrained", "yolo26m.pt"))
    parser.add_argument("--sem-model", default=os.path.join(root_dir, "models", "pretrained", "yolo26n-sem.pt"))
    parser.add_argument("--no-teacher", action="store_true", help="Skip teacher COCO class completion")
    parser.add_argument("--fog-aug-ratio", type=float, default=0.25, help="Fraction of train images augmented with synthetic fog")
    parser.add_argument("--max-images", type=int, default=0, help="Cap imported images (0 = all)")
    args = parser.parse_args()

    stats = merge_public_yolo_dataset(
        src_dir=args.source,
        target_dataset_dir=args.target,
        tag=args.tag,
        teacher_model_path="" if args.no_teacher else args.teacher,
        sem_model_path="" if args.no_teacher else args.sem_model,
        fog_aug_ratio=args.fog_aug_ratio,
        max_images=args.max_images,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
