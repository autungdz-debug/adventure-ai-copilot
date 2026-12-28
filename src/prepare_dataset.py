"""Build a clean YOLO dataset from raw driving videos and optional external sample folders."""

import argparse
import glob
import json
import os
import shutil
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from ai_verifiers import SemanticRoadVerifier, cross_class_nms
from safety_warning import TARGET_CLASSES, apply_clahe_dehaze, compute_fog_score
from video_utils import discover_unique_videos, is_ego_mount_box

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
ROAD_OBSTACLE_ID = 80
ROAD_OBSTACLE_NAME = "road_obstacle"


def _load_visual_prompts(vp_dir: str) -> List[Tuple[np.ndarray, Dict[str, np.ndarray]]]:
    """Load (refer_image, visual_prompts dict) pairs from datasets/external_samples/visual_prompts/."""
    refs: List[Tuple[np.ndarray, Dict[str, np.ndarray]]] = []
    if not os.path.isdir(vp_dir):
        return refs

    for img_path in sorted(p for p in glob.glob(os.path.join(vp_dir, "*")) if p.lower().endswith(IMAGE_EXTS)):
        base = os.path.splitext(img_path)[0]
        txt_path = f"{base}.txt"
        if not os.path.exists(txt_path):
            continue
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        bboxes = []
        cls_ids = []
        with open(txt_path, encoding="utf-8-sig") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                _, cx, cy, bw, bh = [float(x) for x in parts[:5]]
                x1 = max(0.0, (cx - bw / 2.0) * w)
                y1 = max(0.0, (cy - bh / 2.0) * h)
                x2 = min(float(w), (cx + bw / 2.0) * w)
                y2 = min(float(h), (cy + bh / 2.0) * h)
                if x2 > x1 and y2 > y1:
                    bboxes.append([x1, y1, x2, y2])
                    cls_ids.append(0)
        if bboxes:
            refs.append((img, {"bboxes": np.array(bboxes, dtype=np.float32), "cls": np.array(cls_ids, dtype=np.int32)}))
    return refs


def _detect_visual_prompt_obstacles(
    vp_model,
    vp_predictor_cls,
    vp_refs: List[Tuple[np.ndarray, Dict[str, np.ndarray]]],
    frame: np.ndarray,
    sem_verifier: Optional[SemanticRoadVerifier] = None,
    sem_mask: Optional[np.ndarray] = None,
    conf: float = 0.25,
) -> List[str]:
    """Run YOLOE Visual Prompt on road horizon crop to label custom road_obstacle boxes."""
    if vp_model is None or not vp_refs:
        return []
    h, w = frame.shape[:2]
    y0, y1 = int(0.22 * h), int(0.74 * h)
    crop = frame[y0:y1, :]
    lines: List[str] = []

    for ref_img, vp in vp_refs:
        res = vp_model.predict(
            crop,
            refer_image=ref_img,
            visual_prompts=vp,
            predictor=vp_predictor_cls,
            imgsz=640,
            conf=conf,
            verbose=False,
        )[0]
        if res.boxes is None:
            continue
        for box in res.boxes:
            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
            bconf = float(box.conf[0].item())
            fx1, fy1, fx2, fy2 = bx1, by1 + y0, bx2, by2 + y0
            if is_ego_mount_box(fx1, fy1, fx2, fy2, w, h, label=ROAD_OBSTACLE_NAME):
                continue
            if sem_verifier is not None and sem_mask is not None:
                ok_sem, _ = sem_verifier.verify_box(
                    sem_mask, int(fx1), int(fy1), int(fx2), int(fy2), ROAD_OBSTACLE_NAME, bconf, frame_w=w, frame_h=h
                )
                if not ok_sem:
                    continue
            bw = max(0.0, min(1.0, (fx2 - fx1) / w))
            bh = max(0.0, min(1.0, (fy2 - fy1) / h))
            # Guard against overly wide background merges on slim road obstacles
            if bw <= 0.008 or bh <= 0.025 or bw > 0.28:
                continue
            cx = max(0.0, min(1.0, 0.5 * (fx1 + fx2) / w))
            cy = max(0.0, min(1.0, 0.5 * (fy1 + fy2) / h))
            lines.append(f"{ROAD_OBSTACLE_ID} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def _sample_video_indices(total_frames: int, fps: float, stride_sec: float, min_samples: int, max_samples: int) -> List[int]:
    if total_frames <= 0:
        return []
    step = max(1, int(round(max(fps, 1.0) * stride_sec)))
    indices = list(range(0, total_frames, step))
    if len(indices) < min_samples:
        count = min(total_frames, min_samples)
        indices = sorted({int(round(i * (total_frames - 1) / max(count - 1, 1))) for i in range(count)})
    elif len(indices) > max_samples:
        indices = sorted({indices[int(round(i * (len(indices) - 1) / (max_samples - 1)))] for i in range(max_samples)})
    return indices


def _split_train_val_indices(indices: List[int], val_ratio: float = 0.2, buffer_frames: int = 30) -> Tuple[List[int], List[int]]:
    """Split temporally so val frames come from the tail segment with a buffer gap."""
    if len(indices) < 5:
        return indices, []
    val_count = max(2, int(round(len(indices) * val_ratio)))
    split_pos = len(indices) - val_count
    val_start_frame = indices[split_pos]
    train_idx = [i for i in indices[:split_pos] if (val_start_frame - i) >= buffer_frames]
    val_idx = indices[split_pos:]
    if not train_idx:
        train_idx = indices[:split_pos]
    return train_idx, val_idx


def _export_pseudo_labels(
    teacher: YOLO,
    frame,
    aux_teacher: Optional[YOLO] = None,
    sem_verifier: Optional[SemanticRoadVerifier] = None,
    sem_mask: Optional[np.ndarray] = None,
    target_conf: float = 0.34,
    include_non_target_coco: bool = False,
    extra_coco_conf: float = 0.70,
    imgsz: int = 640,
) -> Tuple[List[str], int, bool, int]:
    """Run multi-teacher + semantic-gated pseudo-labeling and drop ego/background artifacts."""
    h, w = frame.shape[:2]
    is_foggy = compute_fog_score(frame) >= 0.45
    infer_img = apply_clahe_dehaze(frame) if is_foggy else frame

    res = teacher.predict(infer_img, imgsz=imgsz, conf=max(0.26, target_conf - 0.06), verbose=False)[0]
    aux_boxes: List[Tuple[int, Tuple[int, int, int, int]]] = []
    if aux_teacher is not None:
        ares = aux_teacher.predict(infer_img, imgsz=imgsz, conf=0.35, verbose=False)[0]
        if ares.boxes is not None:
            for ab in ares.boxes:
                ax1, ay1, ax2, ay2 = [int(v) for v in ab.xyxy[0].tolist()]
                aux_boxes.append((int(ab.cls[0].item()), (ax1, ay1, ax2, ay2)))

    raw_candidates: List[Tuple[str, float, Tuple[int, int, int, int]]] = []
    name_to_id = {v: k for k, v in teacher.names.items()}
    ego_suppressed = 0
    sem_suppressed = 0

    if res.boxes is not None:
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            label = teacher.names.get(cls_id, str(cls_id))
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            if is_ego_mount_box(x1, y1, x2, y2, w, h, label=label):
                ego_suppressed += 1
                continue

            if cls_id not in TARGET_CLASSES:
                if not include_non_target_coco or conf < extra_coco_conf:
                    continue
            elif conf < target_conf:
                # Keep borderline teacher boxes only when auxiliary teacher agrees
                agreed = False
                for acid, (ax1, ay1, ax2, ay2) in aux_boxes:
                    ix1, iy1 = max(int(x1), ax1), max(int(y1), ay1)
                    ix2, iy2 = min(int(x2), ax2), min(int(y2), ay2)
                    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    if inter > 0:
                        ua = max(1, (int(x2 - x1) * int(y2 - y1)) + ((ax2 - ax1) * (ay2 - ay1)) - inter)
                        if (inter / ua) >= 0.45 and (acid == cls_id or (acid in TARGET_CLASSES and cls_id in TARGET_CLASSES)):
                            agreed = True
                            break
                if not agreed:
                    continue

            if sem_verifier is not None and sem_mask is not None:
                ok_sem, _ = sem_verifier.verify_box(
                    sem_mask, int(x1), int(y1), int(x2), int(y2), label, conf, frame_w=w, frame_h=h
                )
                if not ok_sem:
                    sem_suppressed += 1
                    continue

            raw_candidates.append((label, conf, (int(x1), int(y1), int(x2), int(y2))))

    merged = cross_class_nms(raw_candidates, iou_thresh=0.45)
    lines: List[str] = []
    for label, _, (x1, y1, x2, y2) in merged:
        cls_id = name_to_id.get(label)
        if cls_id is None:
            continue
        cx = max(0.0, min(1.0, 0.5 * (x1 + x2) / w))
        cy = max(0.0, min(1.0, 0.5 * (y1 + y2) / h))
        bw = max(0.0, min(1.0, (x2 - x1) / w))
        bh = max(0.0, min(1.0, (y2 - y1) / h))
        if bw <= 0.005 or bh <= 0.005:
            continue
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    return lines, ego_suppressed, is_foggy, sem_suppressed


def _import_external_samples(
    external_dir: str,
    dataset_dir: str,
    val_ratio: float = 0.2,
    names_map: Optional[Dict[int, str]] = None,
    teacher=None,
    sem_verifier=None,
) -> Dict[str, int]:
    """Import backgrounds/, labeled_images/+labels/, and server_accepted/ (from Sync Server)."""
    stats = {"external_labeled": 0, "external_backgrounds": 0, "external_server_accepted": 0}
    if not os.path.isdir(external_dir):
        return stats

    name_to_id: Dict[str, int] = {}
    if names_map:
        for cid, cname in names_map.items():
            name_to_id[str(cname).strip().lower()] = int(cid)
    name_to_id.setdefault(ROAD_OBSTACLE_NAME, ROAD_OBSTACLE_ID)

    # Ensure output split dirs exist
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        os.makedirs(os.path.join(dataset_dir, sub), exist_ok=True)

    # 1. Background negative samples (no obstacles -> empty .txt)
    bg_dir = os.path.join(external_dir, "backgrounds")
    if os.path.isdir(bg_dir):
        bg_imgs = sorted(
            p for p in glob.glob(os.path.join(bg_dir, "*")) if p.lower().endswith(IMAGE_EXTS)
        )
        for idx, img_path in enumerate(bg_imgs):
            split = "val" if (idx % max(1, int(round(1.0 / val_ratio))) == 0 and len(bg_imgs) >= 5) else "train"
            stem = f"ext_bg_{idx:04d}_{os.path.splitext(os.path.basename(img_path))[0][:24]}"
            ext = os.path.splitext(img_path)[1].lower()
            shutil.copy2(img_path, os.path.join(dataset_dir, "images", split, f"{stem}{ext}"))
            open(os.path.join(dataset_dir, "labels", split, f"{stem}.txt"), "w", encoding="utf-8").close()
            stats["external_backgrounds"] += 1

    # 2. Pre-labeled images + YOLO .txt annotations
    lbl_img_dir = os.path.join(external_dir, "labeled_images")
    lbl_txt_dir = os.path.join(external_dir, "labels")
    if os.path.isdir(lbl_img_dir):
        imgs = sorted(
            p for p in glob.glob(os.path.join(lbl_img_dir, "*")) if p.lower().endswith(IMAGE_EXTS)
        )
        for idx, img_path in enumerate(imgs):
            base = os.path.splitext(os.path.basename(img_path))[0]
            txt_candidate = os.path.join(lbl_txt_dir, f"{base}.txt")
            if not os.path.exists(txt_candidate):
                txt_candidate = os.path.join(lbl_img_dir, f"{base}.txt")
            if not os.path.exists(txt_candidate):
                continue
            split = "val" if (idx % max(1, int(round(1.0 / val_ratio))) == 0 and len(imgs) >= 5) else "train"
            stem = f"ext_lbl_{idx:04d}_{base[:24]}"
            ext = os.path.splitext(img_path)[1].lower()
            shutil.copy2(img_path, os.path.join(dataset_dir, "images", split, f"{stem}{ext}"))
            shutil.copy2(txt_candidate, os.path.join(dataset_dir, "labels", split, f"{stem}.txt"))
            stats["external_labeled"] += 1

    # 3. Accepted field captures exported from Sync Server (server_accepted/accepted_manifest.json)
    srv_dir = os.path.join(external_dir, "server_accepted")
    manifest_path = os.path.join(srv_dir, "accepted_manifest.json")
    if os.path.isdir(srv_dir) and os.path.exists(manifest_path):
        try:
            with open(manifest_path, encoding="utf-8") as mf:
                manifest_items = json.load(mf)
        except Exception:
            manifest_items = []
        if not isinstance(manifest_items, list):
            manifest_items = []

        for idx, item in enumerate(manifest_items):
            if not isinstance(item, dict):
                continue
            img_name = str(item.get("image_filename") or "").strip()
            if not img_name:
                continue
            img_path = os.path.join(srv_dir, img_name)
            if not os.path.exists(img_path):
                continue

            yolo_lines: List[str] = []
            raw_dets = item.get("detections_json", "[]")
            try:
                dets = json.loads(raw_dets) if isinstance(raw_dets, str) else raw_dets
            except Exception:
                dets = []

            if isinstance(dets, list):
                for d in dets:
                    if not isinstance(d, dict):
                        continue
                    lbl = str(d.get("label", "")).strip().lower()
                    cid = name_to_id.get(lbl)
                    if cid is None:
                        continue
                    x1 = max(0.0, min(1.0, float(d.get("x1", 0.0))))
                    y1 = max(0.0, min(1.0, float(d.get("y1", 0.0))))
                    x2 = max(0.0, min(1.0, float(d.get("x2", 0.0))))
                    y2 = max(0.0, min(1.0, float(d.get("y2", 0.0))))
                    bw = x2 - x1
                    bh = y2 - y1
                    if bw <= 0.006 or bh <= 0.006:
                        continue
                    cx = x1 + bw * 0.5
                    cy = y1 + bh * 0.5
                    yolo_lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

            # Fallback to teacher auto-label if phone sent an image with empty detections_json
            if not yolo_lines and teacher is not None:
                img_bgr = cv2.imread(img_path)
                if img_bgr is not None:
                    ih, iw = img_bgr.shape[:2]
                    sem_mask = sem_verifier.predict_mask(img_bgr) if sem_verifier is not None else None
                    res = teacher.predict(img_bgr, imgsz=640, conf=0.35, verbose=False)[0]
                    if res.boxes is not None:
                        for b in res.boxes:
                            cid = int(b.cls[0].item())
                            if cid >= ROAD_OBSTACLE_ID:
                                continue
                            bx1, by1, bx2, by2 = [int(round(v)) for v in b.xyxy[0].tolist()]
                            b_conf = float(b.conf[0].item())
                            b_lbl = teacher.names.get(cid, str(cid))
                            if is_ego_mount_box(bx1, by1, bx2, by2, iw, ih, label=b_lbl):
                                continue
                            if sem_verifier is not None and sem_mask is not None:
                                valid_sem, _ = sem_verifier.verify_box(
                                    sem_mask, bx1, by1, bx2, by2, b_lbl, b_conf, frame_w=iw, frame_h=ih
                                )
                                if not valid_sem:
                                    continue
                            bw = (bx2 - bx1) / iw
                            bh = (by2 - by1) / ih
                            if bw > 0.008 and bh > 0.008:
                                cx = ((bx1 + bx2) * 0.5) / iw
                                cy = ((by1 + by2) * 0.5) / ih
                                yolo_lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

            if not yolo_lines:
                continue

            split = "val" if (idx % max(1, int(round(1.0 / val_ratio))) == 0 and len(manifest_items) >= 5) else "train"
            base = os.path.splitext(img_name)[0][:24]
            stem = f"ext_srv_{idx:04d}_{base}"
            ext = os.path.splitext(img_name)[1].lower() or ".jpg"
            shutil.copy2(img_path, os.path.join(dataset_dir, "images", split, f"{stem}{ext}"))
            with open(os.path.join(dataset_dir, "labels", split, f"{stem}.txt"), "w", encoding="utf-8") as lf:
                lf.write("\n".join(yolo_lines) + "\n")
            stats["external_server_accepted"] += 1

    return stats


def _emit_horizon_zoom_sample(
    frame: np.ndarray,
    lines: List[str],
    v_stem: str,
    frame_idx: int,
    dataset_dir: str,
    names_map: Dict[int, str],
    summary: Dict[str, object],
) -> int:
    """Create a horizon-cropped training sample (matching runtime Horizon Zoom scale)."""
    h, w = frame.shape[:2]
    hx0, hy0 = int(0.06 * w), int(0.16 * h)
    hx1, hy1 = int(0.94 * w), int(0.68 * h)
    cw, ch = max(1, hx1 - hx0), max(1, hy1 - hy0)
    crop = frame[hy0:hy1, hx0:hx1]

    crop_lines: List[str] = []
    for line in lines:
        cid, cx, cy, bw, bh = [float(v) for v in line.split()[:5]]
        cid = int(cid)
        x1 = max(float(hx0), (cx - bw / 2.0) * w)
        y1 = max(float(hy0), (cy - bh / 2.0) * h)
        x2 = min(float(hx1), (cx + bw / 2.0) * w)
        y2 = min(float(hy1), (cy + bh / 2.0) * h)
        nbw = (x2 - x1) / cw
        nbh = (y2 - y1) / ch
        if nbw < 0.012 or nbh < 0.025:
            continue
        ncx = ((x1 + x2) * 0.5 - hx0) / cw
        ncy = ((y1 + y2) * 0.5 - hy0) / ch
        crop_lines.append(f"{cid} {ncx:.6f} {ncy:.6f} {nbw:.6f} {nbh:.6f}")

    if not crop_lines:
        return 0

    img_name = f"{v_stem}_f{frame_idx:05d}_hz.jpg"
    lbl_name = f"{v_stem}_f{frame_idx:05d}_hz.txt"
    cv2.imwrite(os.path.join(dataset_dir, "images", "train", img_name), crop)
    with open(os.path.join(dataset_dir, "labels", "train", lbl_name), "w", encoding="utf-8") as lf:
        lf.write("\n".join(crop_lines))

    summary["total_train_images"] += 1
    for line in crop_lines:
        cid = int(line.split()[0])
        cname = names_map.get(cid, str(cid))
        summary["class_counts"][cname] = summary["class_counts"].get(cname, 0) + 1
    return len(crop_lines)


def _save_labeled_frame(
    frame: np.ndarray,
    frame_idx: int,
    v_stem: str,
    split: str,
    dataset_dir: str,
    teacher: YOLO,
    aux_teacher: Optional[YOLO],
    sem_verifier: Optional[SemanticRoadVerifier],
    vp_model,
    vp_predictor_cls,
    vp_refs,
    names_map: Dict[int, str],
    summary: Dict[str, object],
) -> Tuple[int, int, bool, int, int]:
    """Export multi-teacher + semantic-gated + visual-prompt labels for a single frame."""
    sem_mask = sem_verifier.predict_mask(frame) if sem_verifier is not None and sem_verifier.available else None
    lines, ego_cnt, is_foggy, sem_cnt = _export_pseudo_labels(
        teacher, frame, aux_teacher=aux_teacher, sem_verifier=sem_verifier, sem_mask=sem_mask
    )
    vp_lines = _detect_visual_prompt_obstacles(
        vp_model, vp_predictor_cls, vp_refs, frame, sem_verifier=sem_verifier, sem_mask=sem_mask
    )
    all_lines = lines + vp_lines

    img_name = f"{v_stem}_f{frame_idx:05d}.jpg"
    lbl_name = f"{v_stem}_f{frame_idx:05d}.txt"
    cv2.imwrite(os.path.join(dataset_dir, "images", split, img_name), frame)
    with open(os.path.join(dataset_dir, "labels", split, lbl_name), "w", encoding="utf-8") as lf:
        lf.write("\n".join(all_lines))

    summary[f"total_{split}_images"] += 1
    for line in all_lines:
        cid = int(line.split()[0])
        cname = names_map.get(cid, str(cid))
        summary["class_counts"][cname] = summary["class_counts"].get(cname, 0) + 1

    extra_hz = 0
    if split == "train" and vp_lines:
        extra_hz = _emit_horizon_zoom_sample(
            frame, all_lines, v_stem, frame_idx, dataset_dir, names_map, summary
        )

    return len(all_lines) + extra_hz, ego_cnt, is_foggy, len(vp_lines), sem_cnt


def build_dataset(
    root_dir: str,
    dataset_dir: str,
    teacher_model: str,
    aux_teacher_model: str = "",
    sem_model_path: str = "",
    vp_model_path: str = "",
    stride_sec: float = 0.75,
    min_per_video: int = 16,
    max_per_video: int = 65,
    val_ratio: float = 0.2,
    clean: bool = True,
) -> Dict[str, object]:
    if clean and os.path.exists(dataset_dir):
        shutil.rmtree(dataset_dir)

    for split in ("train", "val"):
        os.makedirs(os.path.join(dataset_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(dataset_dir, "labels", split), exist_ok=True)

    videos, skipped = discover_unique_videos(root_dir)
    if not videos:
        raise RuntimeError(f"No videos found under {root_dir}")

    teacher = YOLO(teacher_model)
    aux_teacher = (
        YOLO(aux_teacher_model)
        if aux_teacher_model and os.path.exists(aux_teacher_model) and os.path.abspath(aux_teacher_model) != os.path.abspath(teacher_model)
        else None
    )
    sem_verifier = SemanticRoadVerifier(sem_model_path) if sem_model_path and os.path.exists(sem_model_path) else None
    if sem_verifier and sem_verifier.available:
        print(f"[Semantic Gate] Enabled via {os.path.basename(sem_model_path)}")
    if aux_teacher is not None:
        print(f"[Multi-Teacher] Primary={os.path.basename(teacher_model)} + Aux={os.path.basename(aux_teacher_model)}")

    names_map = dict(teacher.names)
    names_map[ROAD_OBSTACLE_ID] = ROAD_OBSTACLE_NAME

    ext_dir = os.path.join(root_dir, "datasets", "external_samples")
    vp_refs = _load_visual_prompts(os.path.join(ext_dir, "visual_prompts"))
    vp_model = None
    vp_predictor_cls = None
    if vp_refs and vp_model_path and os.path.exists(vp_model_path):
        from ultralytics import YOLOE
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

        vp_model = YOLOE(vp_model_path)
        vp_predictor_cls = YOLOEVPSegPredictor
        print(f"[Visual Prompts] Loaded {len(vp_refs)} custom obstacle reference(s) via {os.path.basename(vp_model_path)}")

    summary: Dict[str, object] = {
        "teacher_model": teacher_model,
        "aux_teacher_model": aux_teacher_model if aux_teacher is not None else "",
        "semantic_gate_model": sem_model_path if sem_verifier is not None else "",
        "visual_prompt_refs": len(vp_refs),
        "skipped_duplicates": [os.path.relpath(p, root_dir) for p in skipped],
        "videos": [],
        "total_train_images": 0,
        "total_val_images": 0,
        "total_boxes": 0,
        "total_ego_suppressed": 0,
        "total_sem_suppressed": 0,
        "foggy_frames_dehazed": 0,
        "class_counts": {},
    }

    for v_idx, vp in enumerate(videos, 1):
        rel = os.path.relpath(vp, root_dir)
        cap = cv2.VideoCapture(vp)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sampled = _sample_video_indices(total_frames, fps, stride_sec, min_per_video, max_per_video)
        train_idx, val_idx = _split_train_val_indices(sampled, val_ratio=val_ratio, buffer_frames=int(fps * 1.5))
        split_map = {i: "train" for i in train_idx}
        split_map.update({i: "val" for i in val_idx})

        v_stem = f"v{v_idx:02d}_{os.path.splitext(os.path.basename(vp))[0][:18]}"
        v_boxes = 0
        v_ego = 0
        v_sem = 0
        v_fog = 0
        vp_hit_frames: List[int] = []

        for frame_idx in sorted(split_map.keys()):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                continue

            split = split_map[frame_idx]
            n_boxes, ego_cnt, is_foggy, n_vp, sem_cnt = _save_labeled_frame(
                frame, frame_idx, v_stem, split, dataset_dir, teacher,
                aux_teacher, sem_verifier, vp_model, vp_predictor_cls, vp_refs, names_map, summary,
            )
            v_boxes += n_boxes
            v_ego += ego_cnt
            v_sem += sem_cnt
            if is_foggy:
                v_fog += 1
            if n_vp > 0:
                vp_hit_frames.append(frame_idx)

        # Dense mining around clustered visual prompt hits (keeps distant scenes separate)
        extra_train = 0
        extra_val = 0
        if vp_hit_frames and vp_model is not None:
            clusters: List[List[int]] = [[vp_hit_frames[0]]]
            for hf in vp_hit_frames[1:]:
                if hf - clusters[-1][-1] <= int(fps * 4.0):
                    clusters[-1].append(hf)
                else:
                    clusters.append([hf])

            for cl in clusters:
                win_start = max(0, cl[0] - int(fps * 3.0))
                win_end = min(total_frames - 1, cl[-1] + int(fps * 3.0))
                dense_cands = [i for i in range(win_start, win_end + 1, 6) if i not in split_map]
                d_train, d_val = _split_train_val_indices(dense_cands, val_ratio=0.25, buffer_frames=18)
                dense_map = {i: "train" for i in d_train}
                dense_map.update({i: "val" for i in d_val})
                for frame_idx in sorted(dense_map.keys()):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ok, frame = cap.read()
                    if not ok:
                        continue
                    split = dense_map[frame_idx]
                    n_boxes, ego_cnt, is_foggy, _, sem_cnt = _save_labeled_frame(
                        frame, frame_idx, v_stem, split, dataset_dir, teacher,
                        aux_teacher, sem_verifier, vp_model, vp_predictor_cls, vp_refs, names_map, summary,
                    )
                    v_boxes += n_boxes
                    v_ego += ego_cnt
                    v_sem += sem_cnt
                    if is_foggy:
                        v_fog += 1
                    if split == "train":
                        extra_train += 1
                    else:
                        extra_val += 1

        cap.release()
        summary["total_boxes"] += v_boxes
        summary["total_ego_suppressed"] += v_ego
        summary["total_sem_suppressed"] += v_sem
        summary["foggy_frames_dehazed"] += v_fog
        summary["videos"].append(
            {
                "path": rel,
                "fps": round(fps, 2),
                "total_frames": total_frames,
                "train_frames": len(train_idx) + extra_train,
                "val_frames": len(val_idx) + extra_val,
                "boxes": v_boxes,
                "ego_suppressed": v_ego,
                "sem_suppressed": v_sem,
                "foggy_dehazed": v_fog,
            }
        )
        print(
            f"[Dataset] {rel}: train={len(train_idx) + extra_train} val={len(val_idx) + extra_val} "
            f"boxes={v_boxes} ego_filtered={v_ego} sem_filtered={v_sem} foggy={v_fog}"
        )

    ext_stats = _import_external_samples(
        ext_dir,
        dataset_dir,
        val_ratio=val_ratio,
        names_map=names_map,
        teacher=teacher,
        sem_verifier=sem_verifier,
    )
    summary["external_samples"] = ext_stats

    data_yaml = {
        "path": os.path.abspath(dataset_dir),
        "train": "images/train",
        "val": "images/val",
        "names": names_map,
    }
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as yf:
        yaml.safe_dump(data_yaml, yf, sort_keys=False, allow_unicode=True)

    summary_path = os.path.join(dataset_dir, "dataset_summary.json")
    with open(summary_path, "w", encoding="utf-8") as sf:
        json.dump(summary, sf, ensure_ascii=False, indent=2)

    print(
        f"[Dataset Ready] train={summary['total_train_images']} val={summary['total_val_images']} "
        f"boxes={summary['total_boxes']} ego_suppressed={summary['total_ego_suppressed']} "
        f"sem_suppressed={summary['total_sem_suppressed']}"
    )
    return summary


def main() -> None:
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    yolo26m_path = os.path.join(root_dir, "models", "pretrained", "yolo26m.pt")
    yolov8m_path = os.path.join(root_dir, "models", "teacher", "yolov8m.pt")
    default_teacher = yolo26m_path if os.path.exists(yolo26m_path) else yolov8m_path
    default_sem = os.path.join(root_dir, "models", "pretrained", "yolo26n-sem.pt")

    parser = argparse.ArgumentParser(description="Prepare YOLO training dataset from videos and sample data")
    parser.add_argument("--root", default=root_dir)
    parser.add_argument("--dataset-dir", default=os.path.join(root_dir, "datasets", "adventure_adas"))
    parser.add_argument("--teacher", default=default_teacher)
    parser.add_argument("--aux-teacher", default=yolov8m_path)
    parser.add_argument("--sem-model", default=default_sem)
    parser.add_argument("--vp-model", default=os.path.join(root_dir, "models", "teacher", "yoloe-11s-seg.pt"))
    parser.add_argument("--stride-sec", type=float, default=0.75)
    parser.add_argument("--min-per-video", type=int, default=16)
    parser.add_argument("--max-per-video", type=int, default=65)
    parser.add_argument("--no-clean", action="store_true")
    args = parser.parse_args()

    teacher_path = args.teacher
    if not os.path.exists(teacher_path):
        os.makedirs(os.path.dirname(teacher_path), exist_ok=True)
        teacher_path = "yolov8m.pt" if os.path.basename(teacher_path) == "yolov8m.pt" else teacher_path

    build_dataset(
        root_dir=args.root,
        dataset_dir=args.dataset_dir,
        teacher_model=teacher_path,
        aux_teacher_model=args.aux_teacher,
        sem_model_path=args.sem_model,
        vp_model_path=args.vp_model,
        stride_sec=args.stride_sec,
        min_per_video=args.min_per_video,
        max_per_video=args.max_per_video,
        clean=not args.no_clean,
    )


if __name__ == "__main__":
    main()
