"""Safety warning (ADAS) module for motorcycle / outdoor adventure video analysis."""

from dataclasses import dataclass, field
import os
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from ultralytics import YOLO

from ai_verifiers import (
    DepthSceneVerifier,
    SemanticRoadVerifier,
    TemporalBoxTracker,
    cross_class_nms,
    is_crop_edge_clipped,
)
from distance_models import DistanceDiagnosisEngine
from video_utils import is_ego_mount_box

# COCO class IDs relevant to road & adventure safety (vehicles, pedestrians, road signs, animals)
TARGET_CLASSES: Dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic light",
    11: "stop sign",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    80: "road_obstacle",
}

OPEN_VOCAB_PROMPTS: List[str] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic light",
    "stop sign",
    "traffic sign",
    "road sign",
    "traffic cone",
    "road barrier",
    "bollard",
    "dog",
    "cow",
    "horse",
    "pothole",
    "rock",
]

HAZARD_LABELS = {
    "person",
    "bicycle",
    "motorcycle",
    "car",
    "bus",
    "truck",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "traffic cone",
    "road barrier",
    "bollard",
    "pothole",
    "rock",
    "road_obstacle",
}

RISK_ORDER = {"SAFE": 0, "CAUTION": 1, "DANGER": 2}
RISK_COLORS = {
    "SAFE": (80, 200, 120),
    "CAUTION": (0, 200, 255),
    "DANGER": (40, 40, 245),
    "FAR": (255, 200, 70),
    "FAR100": (255, 135, 190),
}

REAL_HEIGHT_METERS: Dict[str, float] = {
    "person": 1.65,
    "bicycle": 1.35,
    "motorcycle": 1.35,
    "car": 1.55,
    "bus": 3.00,
    "truck": 2.80,
    "cat": 0.35,
    "dog": 0.55,
    "horse": 1.55,
    "sheep": 0.85,
    "cow": 1.50,
    "traffic light": 0.80,
    "stop sign": 0.75,
    "traffic sign": 0.75,
    "road sign": 0.75,
    "traffic cone": 0.70,
    "road barrier": 1.00,
    "bollard": 0.90,
    "pothole": 0.50,
    "rock": 0.75,
    "road_obstacle": 1.00,
}


def estimate_distance_meters(label: str, height_ratio: float, focal_norm: float = 0.85) -> float:
    """Estimate metric distance [1.5m .. 130m] from normalized bounding-box height."""
    real_h = REAL_HEIGHT_METERS.get(label, 1.50)
    dist = (real_h * focal_norm) / max(height_ratio, 0.008)
    return round(max(1.5, min(130.0, dist)), 1)


@dataclass
class DetectionItem:
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    risk: str
    height_ratio: float
    in_corridor: bool
    distance_m: float = 0.0
    relative_speed_mps: float = 0.0
    distance_source: str = "GEO_CAL"


@dataclass
class FrameAnalysis:
    frame_idx: int
    timestamp_sec: float
    overall_risk: str
    fog_score: float
    is_foggy: bool
    pan_dx: float
    inattention_alert: bool
    scenic_pan: bool
    detections: List[DetectionItem] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    nearest_distance_m: Optional[float] = None
    far_100m_warning: bool = False
    depth_map: Optional[np.ndarray] = None


def _patch_fog_score(gray_patch: np.ndarray) -> float:
    contrast_std = float(np.std(gray_patch))
    edges = cv2.Canny(gray_patch, 50, 150)
    edge_density = float(np.mean(edges > 0))
    brightness = float(np.mean(gray_patch))

    low_contrast = max(0.0, min(1.0, (55.0 - contrast_std) / 35.0))
    low_edges = max(0.0, min(1.0, (0.09 - edge_density) / 0.07))
    bright_haze = max(0.0, min(1.0, (brightness - 110.0) / 90.0))
    return 0.50 * low_contrast + 0.35 * low_edges + 0.15 * bright_haze


def compute_fog_score(frame: np.ndarray) -> float:
    """Return a normalized fog score in [0, 1] checking both full frame and horizon band."""
    small = cv2.resize(frame, (320, 180))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    full_score = _patch_fog_score(gray)
    # Wet/dark foreground asphalt lowers full-frame brightness; inspect horizon band [0.15h..0.55h]
    horizon_band = gray[int(0.15 * 180):int(0.55 * 180), :]
    band_score = _patch_fog_score(horizon_band) if horizon_band.size > 0 else full_score
    return round(max(full_score, band_score), 3)


def apply_clahe_dehaze(frame: np.ndarray, clip_limit: float = 2.4) -> np.ndarray:
    """Enhance local contrast in hazy/foggy conditions via CLAHE on L channel."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)
    merged = cv2.merge((l_enhanced, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def build_corridor_polygons(width: int, height: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 100m deep-horizon, far-watch (35-65m), caution, and danger trapezoidal safety corridors."""
    horizon_100m_poly = np.array(
        [
            [int(0.41 * width), int(0.18 * height)],
            [int(0.59 * width), int(0.18 * height)],
            [int(0.68 * width), int(0.42 * height)],
            [int(0.32 * width), int(0.42 * height)],
        ],
        dtype=np.int32,
    )
    far_poly = np.array(
        [
            [int(0.37 * width), int(0.24 * height)],
            [int(0.63 * width), int(0.24 * height)],
            [int(0.76 * width), int(0.56 * height)],
            [int(0.24 * width), int(0.56 * height)],
        ],
        dtype=np.int32,
    )
    caution_poly = np.array(
        [
            [int(0.34 * width), int(0.36 * height)],
            [int(0.66 * width), int(0.36 * height)],
            [int(0.92 * width), int(0.96 * height)],
            [int(0.08 * width), int(0.96 * height)],
        ],
        dtype=np.int32,
    )
    danger_poly = np.array(
        [
            [int(0.37 * width), int(0.58 * height)],
            [int(0.63 * width), int(0.58 * height)],
            [int(0.84 * width), int(0.96 * height)],
            [int(0.16 * width), int(0.96 * height)],
        ],
        dtype=np.int32,
    )
    return horizon_100m_poly, far_poly, caution_poly, danger_poly


def _point_in_poly(poly: np.ndarray, x: float, y: float) -> bool:
    return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0


def _iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


SIGN_SYNONYMS = {"traffic sign", "road sign", "stop sign"}


def _nms_raw_detections(
    raw_dets: List[Tuple[str, float, Tuple[int, int, int, int]]],
    iou_thresh: float = 0.45,
) -> List[Tuple[str, float, Tuple[int, int, int, int]]]:
    """Merge full-frame and horizon-zoom detections with cross-class/synonym-aware NMS."""
    return cross_class_nms(raw_dets, iou_thresh=iou_thresh)


def resolve_default_model(root_dir: Optional[str] = None, open_vocab: bool = False) -> str:
    """Prefer fine-tuned Adventure model (or YOLOWorld if open_vocab=True)."""
    base = root_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if open_vocab:
        world_pt = os.path.join(base, "models", "yolov8s-worldv2.pt")
        return world_pt if os.path.exists(world_pt) else "yolov8s-worldv2.pt"
    custom_pt = os.path.join(base, "models", "adventure_yolov8n.pt")
    if os.path.exists(custom_pt):
        return custom_pt
    return os.path.join(base, "yolov8n.pt") if os.path.exists(os.path.join(base, "yolov8n.pt")) else "yolov8n.pt"


class SafetyAnalyzer:
    """Runs YOLO/YOLOWorld detection, horizon-zoom far scan, fog dehaze, and corridor risk scoring."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        conf_threshold: float = 0.28,
        enable_horizon_zoom: bool = True,
        open_vocab: bool = False,
        depth_model_path: Optional[str] = None,
        sem_model_path: Optional[str] = None,
        enable_depth: bool = True,
        enable_semantic: bool = False,
    ) -> None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        resolved = model_path or resolve_default_model(open_vocab=open_vocab)
        self.open_vocab = open_vocab or ("world" in os.path.basename(resolved).lower())
        if self.open_vocab:
            from ultralytics import YOLOWorld

            self.model = YOLOWorld(resolved)
            self.model.set_classes(OPEN_VOCAB_PROMPTS)
            self._class_filter = None
        else:
            self.model = YOLO(resolved)
            self._class_filter = list(TARGET_CLASSES.keys())

        self.model_path = resolved
        self.conf_threshold = conf_threshold
        self.enable_horizon_zoom = enable_horizon_zoom
        self.enable_depth = enable_depth
        self.enable_semantic = enable_semantic

        default_depth_pt = os.path.join(base_dir, "models", "pretrained", "yolo26n-depth.pt")
        resolved_depth = depth_model_path or (default_depth_pt if os.path.exists(default_depth_pt) else None)
        self.depth_verifier = DepthSceneVerifier(resolved_depth if enable_depth else None)

        default_sem_pt = os.path.join(base_dir, "models", "pretrained", "yolo26n-sem.pt")
        resolved_sem = sem_model_path or (default_sem_pt if os.path.exists(default_sem_pt) else None)
        self.sem_verifier = SemanticRoadVerifier(resolved_sem if enable_semantic else None)

        self.distance_engine = DistanceDiagnosisEngine()
        self.tracker = TemporalBoxTracker()
        self.last_depth_map: Optional[np.ndarray] = None
        self._depth_frame_counter = 0

        self._prev_small_gray: Optional[np.ndarray] = None
        self._sustained_pan_frames = 0
        self._pan_direction = 0
        self._prev_box_heights: List[Tuple[str, float, float]] = []
        self._prev_frame_idx: Optional[int] = None

    def reset_temporal_state(self) -> None:
        self._prev_small_gray = None
        self._sustained_pan_frames = 0
        self._pan_direction = 0
        self._prev_box_heights = []
        self._prev_frame_idx = None
        self.distance_engine.reset()
        self.tracker.reset()
        self.last_depth_map = None
        self._depth_frame_counter = 0

    def _estimate_horizontal_pan(self, frame: np.ndarray, fps: float) -> Tuple[float, bool, bool]:
        small = cv2.resize(frame, (160, 90))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self._prev_small_gray is None:
            self._prev_small_gray = gray
            return 0.0, False, False

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_small_gray, gray, None, 0.5, 2, 11, 2, 5, 1.1, 0
        )
        self._prev_small_gray = gray
        # Focus on upper-middle band to avoid road surface motion bias
        band = flow[15:65, 20:140, 0]
        median_dx = float(np.median(band))

        if abs(median_dx) >= 1.4:
            direction = 1 if median_dx > 0 else -1
            if direction == self._pan_direction:
                self._sustained_pan_frames += 1
            else:
                self._pan_direction = direction
                self._sustained_pan_frames = 1
        else:
            self._sustained_pan_frames = max(0, self._sustained_pan_frames - 2)
            if self._sustained_pan_frames == 0:
                self._pan_direction = 0

        pan_seconds = self._sustained_pan_frames / max(fps, 1.0)
        inattention = pan_seconds >= 1.2
        scenic_pan = 0.45 <= pan_seconds < 2.5 and abs(median_dx) >= 1.2
        return round(median_dx, 2), inattention, scenic_pan

    def _extract_raw_detections(
        self,
        image: np.ndarray,
        conf_thresh: float,
        offset_x: int = 0,
        offset_y: int = 0,
        full_w: int = 0,
        full_h: int = 0,
    ) -> List[Tuple[str, float, Tuple[int, int, int, int]]]:
        """Run underlying model and return (label, conf, full-frame xyxy) tuples."""
        kwargs = {"conf": conf_thresh, "verbose": False}
        if self._class_filter is not None:
            kwargs["classes"] = self._class_filter
        results = self.model.predict(image, **kwargs)
        raw: List[Tuple[str, float, Tuple[int, int, int, int]]] = []
        if not results or results[0].boxes is None:
            return raw

        for box in results[0].boxes:
            cls_id = int(box.cls[0].item())
            label = (
                self.model.names.get(cls_id, str(cls_id))
                if self.open_vocab
                else TARGET_CLASSES.get(cls_id, self.model.names.get(cls_id, str(cls_id)))
            )
            conf = float(box.conf[0].item())
            bx1, by1, bx2, by2 = [int(v) for v in box.xyxy[0].tolist()]
            x1, y1, x2, y2 = bx1 + offset_x, by1 + offset_y, bx2 + offset_x, by2 + offset_y
            if is_ego_mount_box(x1, y1, x2, y2, full_w, full_h, label=label):
                continue
            raw.append((label, conf, (x1, y1, x2, y2)))
        return raw

    def analyze_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        fps: float,
        depth_map: Optional[np.ndarray] = None,
    ) -> Tuple[FrameAnalysis, np.ndarray]:
        height, width = frame.shape[:2]
        timestamp_sec = round(frame_idx / max(fps, 1.0), 2)
        horizon_100m_poly, far_poly, caution_poly, danger_poly = build_corridor_polygons(width, height)

        fog_score = compute_fog_score(frame)
        is_foggy = fog_score >= 0.45
        infer_frame = apply_clahe_dehaze(frame) if is_foggy else frame

        pan_dx, inattention_alert, scenic_pan = self._estimate_horizontal_pan(frame, fps)

        raw_dets = self._extract_raw_detections(
            infer_frame, self.conf_threshold, full_w=width, full_h=height
        )
        if self.enable_horizon_zoom and width >= 320 and height >= 320:
            # Pass 2: Mid-horizon scan (25-65m)
            hx0, hy0 = int(0.06 * width), int(0.16 * height)
            hx1, hy1 = int(0.94 * width), int(0.66 * height)
            hw_crop, hh_crop = hx1 - hx0, hy1 - hy0
            horizon_crop = infer_frame[hy0:hy1, hx0:hx1]
            far_conf = max(0.20, self.conf_threshold - 0.06)
            for lbl, c_val, (bx1, by1, bx2, by2) in self._extract_raw_detections(
                horizon_crop, far_conf, offset_x=hx0, offset_y=hy0, full_w=width, full_h=height
            ):
                if is_crop_edge_clipped(bx1, by1, bx2, by2, hx0, hy0, hw_crop, hh_crop, width, height):
                    continue
                raw_dets.append((lbl, c_val, (bx1, by1, bx2, by2)))

            # Pass 3: Deep-horizon telephoto scan (~60-110m road vanishing band)
            dx0, dy0 = int(0.24 * width), int(0.18 * height)
            dx1, dy1 = int(0.76 * width), int(0.48 * height)
            dw_crop, dh_crop = dx1 - dx0, dy1 - dy0
            deep_crop = infer_frame[dy0:dy1, dx0:dx1]
            deep_conf = max(0.16, self.conf_threshold - 0.11)
            for lbl, c_val, (bx1, by1, bx2, by2) in self._extract_raw_detections(
                deep_crop, deep_conf, offset_x=dx0, offset_y=dy0, full_w=width, full_h=height
            ):
                if is_crop_edge_clipped(bx1, by1, bx2, by2, dx0, dy0, dw_crop, dh_crop, width, height):
                    continue
                bw_ratio = (bx2 - bx1) / max(width, 1)
                bh_ratio = (by2 - by1) / max(height, 1)
                if 0.008 <= bh_ratio <= 0.32 and bw_ratio <= 0.35:
                    raw_dets.append((lbl, c_val, (bx1, by1, bx2, by2)))

        merged_dets = cross_class_nms(raw_dets, iou_thresh=0.45)

        if self.enable_semantic and self.sem_verifier.available and merged_dets:
            sem_mask = self.sem_verifier.predict_mask(infer_frame)
            if sem_mask is not None:
                sem_filtered = []
                for lbl, c_val, box in merged_dets:
                    ok_sem, _ = self.sem_verifier.verify_box(
                        sem_mask, box[0], box[1], box[2], box[3], lbl, c_val, frame_w=width, frame_h=height
                    )
                    if ok_sem:
                        sem_filtered.append((lbl, c_val, box))
                merged_dets = sem_filtered

        # Run depth verifier on-demand for near/mid objects or every 2nd frame
        active_depth = depth_map
        if active_depth is None and self.enable_depth and self.depth_verifier.available and merged_dets:
            has_near_mid = any(
                ((b[3] - b[1]) / max(height, 1) >= 0.055) or (b[3] / max(height, 1) >= 0.45)
                for _, _, b in merged_dets
            )
            if has_near_mid or (self._depth_frame_counter % 2 == 0):
                active_depth = self.depth_verifier.predict_depth_map(infer_frame)
            self._depth_frame_counter += 1
        self.last_depth_map = active_depth

        dt_sec = (
            max(1, frame_idx - self._prev_frame_idx) / max(fps, 1.0)
            if self._prev_frame_idx is not None and frame_idx > self._prev_frame_idx
            else 1.0 / max(fps, 1.0)
        )

        # Estimate multi-cue distance & filter obvious floating sky false alarms via depth
        pre_candidates: List[Tuple[str, float, Tuple[int, int, int, int], object]] = []
        depth_kind = "yolo26_depth" if active_depth is not None else "none"
        depth_scale_cal = 1.0
        if active_depth is not None and merged_dets:
            depth_scale_cal = self.distance_engine.calibrate_yolo_depth_frame(
                merged_dets, active_depth, width, height
            )
        for label, conf, (x1, y1, x2, y2) in merged_dets:
            est = self.distance_engine.estimate_box_distance(
                label,
                (x1, y1, x2, y2),
                width,
                height,
                conf=conf,
                depth_map=active_depth,
                depth_kind=depth_kind,
            )
            if active_depth is not None and self.depth_verifier.available:
                ok_depth, _, _ = self.depth_verifier.verify_and_calibrate(
                    active_depth,
                    x1,
                    y1,
                    x2,
                    y2,
                    est.geo_distance_m,
                    conf,
                    frame_w=width,
                    frame_h=height,
                    scale_cal=depth_scale_cal,
                )
                if not ok_depth:
                    continue
            pre_candidates.append((label, conf, (x1, y1, x2, y2), est))

        # TemporalBoxTracker strictly provides Kalman smoothing & velocity (never drops frame-0/100m dets)
        tracker_inputs = [
            (lbl, conf, box, est.distance_m, est.uncertainty_m)
            for lbl, conf, box, est in pre_candidates
        ]
        tracked_list = self.tracker.update(tracker_inputs, width, height, dt_sec)

        detections: List[DetectionItem] = []
        overall_risk = "SAFE"
        curr_box_heights: List[Tuple[str, float, float]] = []
        mid_caution_trigger = False
        far_trigger = False
        far_100m_trigger = False
        nearest_dist: Optional[float] = None

        for (label, conf, (x1, y1, x2, y2), est), trk in zip(pre_candidates, tracked_list):
            cx = 0.5 * (x1 + x2)
            cx_norm = cx / max(width, 1)
            by = float(y2)
            h_ratio = round((y2 - y1) / max(height, 1), 4)

            dist_m = round(trk.ema_dist_m, 1) if trk.hits >= 2 else round(est.distance_m, 1)
            rel_speed = round(trk.relative_speed_mps, 2) if trk.hits >= 2 else 0.0
            if est.source == "HYBRID_DEPTH":
                dist_source = "HYBRID_KALMAN" if trk.hits >= 2 else "HYBRID_DEPTH"
            else:
                dist_source = "GEO_KALMAN" if trk.hits >= 2 else "GEO_CAL"

            in_danger = _point_in_poly(danger_poly, cx, by)
            in_caution = _point_in_poly(caution_poly, cx, by)
            in_far = _point_in_poly(far_poly, cx, by)
            in_100m = _point_in_poly(horizon_100m_poly, cx, by)
            in_corridor = in_danger or in_caution or in_far or in_100m

            looming_rate = max(0.0, trk.looming_rate) if trk.hits >= 2 else 0.0
            if label in HAZARD_LABELS:
                curr_box_heights.append((label, cx_norm, h_ratio))
                matched_prev = [
                    ph for pl, pcx, ph in self._prev_box_heights if pl == label and abs(pcx - cx_norm) <= 0.12
                ]
                if matched_prev:
                    looming_rate = max(looming_rate, (h_ratio - max(matched_prev)) / dt_sec)

            risk = "SAFE"
            if label in HAZARD_LABELS:
                if in_corridor and (nearest_dist is None or dist_m < nearest_dist):
                    nearest_dist = dist_m
                if (
                    (in_danger and h_ratio >= 0.12)
                    or ((in_danger or in_caution) and h_ratio >= 0.28)
                    or ((in_danger or in_caution) and dist_m <= 10.0)
                    or ((in_danger or in_caution) and h_ratio >= 0.08 and looming_rate >= 0.16)
                ):
                    risk = "DANGER"
                elif (in_caution and h_ratio >= 0.042) or h_ratio >= 0.20:
                    risk = "CAUTION"
                    mid_caution_trigger = True
                elif in_far and h_ratio >= 0.022:
                    risk = "CAUTION"
                    far_trigger = True
                elif in_100m and h_ratio >= 0.011 and dist_m <= 110.0:
                    risk = "CAUTION"
                    far_100m_trigger = True

            if RISK_ORDER[risk] > RISK_ORDER[overall_risk]:
                overall_risk = risk

            detections.append(
                DetectionItem(
                    label=label,
                    confidence=round(conf, 2),
                    bbox=(x1, y1, x2, y2),
                    risk=risk,
                    height_ratio=h_ratio,
                    in_corridor=in_corridor,
                    distance_m=dist_m,
                    relative_speed_mps=rel_speed,
                    distance_source=dist_source,
                )
            )

        self._prev_box_heights = curr_box_heights
        self._prev_frame_idx = frame_idx

        # Only flag frame as 100m early warning when the closest CAUTION trigger is actually far (>= 40m)
        pure_100m_warning = (
            overall_risk == "CAUTION"
            and far_100m_trigger
            and not mid_caution_trigger
            and not far_trigger
            and (nearest_dist is None or nearest_dist >= 40.0)
        )

        warnings: List[str] = []
        dist_txt = f" ({nearest_dist:.0f}m)" if nearest_dist is not None else ""
        if overall_risk == "DANGER":
            warnings.append(f"CANH BAO VA CHAM GAN{dist_txt}!")
        elif overall_risk == "CAUTION":
            if pure_100m_warning:
                warnings.append(f"CANH BAO SOM 100M{dist_txt}")
            elif far_trigger and not mid_caution_trigger:
                warnings.append(f"Phat hien vat can tam xa{dist_txt}")
            else:
                warnings.append(f"Chu y vat can phia truoc{dist_txt}")
        if is_foggy:
            warnings.append(f"Suong mu day (CLAHE ON - {fog_score:.2f})")
        if inattention_alert:
            warnings.append("CANH BAO MAT TAP TRUNG (Xoay dau lau)")

        analysis = FrameAnalysis(
            frame_idx=frame_idx,
            timestamp_sec=timestamp_sec,
            overall_risk=overall_risk,
            fog_score=fog_score,
            is_foggy=is_foggy,
            pan_dx=pan_dx,
            inattention_alert=inattention_alert,
            scenic_pan=scenic_pan,
            detections=detections,
            warnings=warnings,
            nearest_distance_m=nearest_dist,
            far_100m_warning=pure_100m_warning,
            depth_map=active_depth,
        )
        rendered = render_hud(
            infer_frame if is_foggy else frame,
            analysis,
            far_poly,
            caution_poly,
            danger_poly,
            horizon_100m_poly=horizon_100m_poly,
        )
        return analysis, rendered


def render_hud(
    frame: np.ndarray,
    analysis: FrameAnalysis,
    far_poly: np.ndarray,
    caution_poly: np.ndarray,
    danger_poly: np.ndarray,
    horizon_100m_poly: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Draw 4-tier safety corridor (up to 100m), detection boxes, and status HUD onto a copy of the frame."""
    canvas = frame.copy()
    overlay = frame.copy()

    if horizon_100m_poly is not None:
        cv2.polylines(overlay, [horizon_100m_poly], True, RISK_COLORS["FAR100"], 1)
    cv2.polylines(overlay, [far_poly], True, RISK_COLORS["FAR"], 1)
    cv2.polylines(overlay, [caution_poly], True, RISK_COLORS["CAUTION"], 2)
    cv2.polylines(overlay, [danger_poly], True, RISK_COLORS["DANGER"], 2)
    cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, canvas)

    for det in analysis.detections:
        x1, y1, x2, y2 = det.bbox
        color = RISK_COLORS[det.risk]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        dist_str = f" {det.distance_m:.0f}m" if det.distance_m > 0 else ""
        tag = f"{det.label} {det.confidence:.2f}{dist_str}"
        if det.risk != "SAFE":
            tag = f"[{det.risk}] {tag}"
        cv2.putText(
            canvas,
            tag,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )

    # Top status bar
    banner_color = RISK_COLORS[analysis.overall_risk]
    cv2.rectangle(canvas, (8, 8), (min(canvas.shape[1] - 8, 560), 96), (20, 20, 24), -1)
    cv2.rectangle(canvas, (8, 8), (min(canvas.shape[1] - 8, 560), 96), banner_color, 2)

    near_txt = f" | near={analysis.nearest_distance_m:.0f}m" if analysis.nearest_distance_m is not None else ""
    status_line = f"RISK: {analysis.overall_risk}{near_txt} | t={analysis.timestamp_sec:.1f}s | fog={analysis.fog_score:.2f}"
    cv2.putText(canvas, status_line, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.54, banner_color, 2, cv2.LINE_AA)

    warn_line = " | ".join(analysis.warnings[:2]) if analysis.warnings else "Duong thong thoang - An toan (100m OK)"
    cv2.putText(canvas, warn_line[:62], (18, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)

    pan_line = f"Objects: {len(analysis.detections)} | Scan: 100m | Pan dx: {analysis.pan_dx:+.2f}"
    cv2.putText(canvas, pan_line, (18, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 200, 220), 1, cv2.LINE_AA)
    return canvas
