"""Multi-model AI verifiers (Semantic Road Gate, Depth Consistency, Cross-Class NMS, Temporal Tracker)."""

from dataclasses import dataclass, field
import os
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from distance_models import KalmanDistanceFilter1D, _normalize_depth_2d


# Cityscapes 19-class semantic indices (yolo26n-sem.pt)
SEM_ROAD = 0
SEM_SIDEWALK = 1
SEM_BUILDING = 2
SEM_WALL = 3
SEM_FENCE = 4
SEM_POLE = 5
SEM_TRAFFIC_LIGHT = 6
SEM_TRAFFIC_SIGN = 7
SEM_VEGETATION = 8
SEM_TERRAIN = 9
SEM_SKY = 10
SEM_PERSON = 11
SEM_RIDER = 12
SEM_CAR = 13
SEM_TRUCK = 14
SEM_BUS = 15
SEM_TRAIN = 16
SEM_MOTORCYCLE = 17
SEM_BICYCLE = 18

SEM_BACKGROUND_IDS = {SEM_BUILDING, SEM_VEGETATION, SEM_TERRAIN, SEM_SKY}
SEM_ROAD_SURFACE_IDS = {SEM_ROAD, SEM_SIDEWALK}
SEM_FOREGROUND_OBSTACLE_IDS = {
    SEM_POLE,
    SEM_TRAFFIC_LIGHT,
    SEM_TRAFFIC_SIGN,
    SEM_PERSON,
    SEM_RIDER,
    SEM_CAR,
    SEM_TRUCK,
    SEM_BUS,
    SEM_TRAIN,
    SEM_MOTORCYCLE,
    SEM_BICYCLE,
}
SEM_VEHICLE_IDS = {SEM_CAR, SEM_TRUCK, SEM_BUS, SEM_TRAIN, SEM_MOTORCYCLE, SEM_BICYCLE, SEM_RIDER}

SIGN_SYNONYMS = {"traffic sign", "road sign", "stop sign"}
HEAVY_VEHICLE_GROUP = {"car", "truck", "bus"}
TWO_WHEELER_GROUP = {"motorcycle", "bicycle"}


def iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Compute intersection-over-union for two xyxy integer boxes."""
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


def is_crop_edge_clipped(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    crop_x: int,
    crop_y: int,
    crop_w: int,
    crop_h: int,
    full_w: int,
    full_h: int,
    margin: int = 3,
) -> bool:
    """Return True if a cropped detection touches an interior crop boundary (partial chopped object)."""
    if full_w <= 0 or full_h <= 0:
        return False
    touches_left = crop_x > 0 and x1 <= crop_x + margin
    touches_top = crop_y > 0 and y1 <= crop_y + margin
    touches_right = (crop_x + crop_w) < full_w and x2 >= (crop_x + crop_w - margin)
    touches_bottom = (crop_y + crop_h) < full_h and y2 >= (crop_y + crop_h - margin)
    return touches_left or touches_top or touches_right or touches_bottom


def cross_class_nms(
    raw_dets: List[Tuple[str, float, Tuple[int, int, int, int]]],
    iou_thresh: float = 0.45,
) -> List[Tuple[str, float, Tuple[int, int, int, int]]]:
    """Merge duplicate boxes across same class, sign synonyms, vehicle groups, and road_obstacle."""
    ordered = sorted(raw_dets, key=lambda item: item[1], reverse=True)
    kept: List[Tuple[str, float, Tuple[int, int, int, int]]] = []
    for cand in ordered:
        c_lbl, _, c_box = cand
        suppressed = False
        for k_lbl, _, k_box in kept:
            iou = iou_xyxy(k_box, c_box)
            if iou <= 0.0:
                continue
            same_or_syn = (
                (k_lbl == c_lbl)
                or (k_lbl in SIGN_SYNONYMS and c_lbl in SIGN_SYNONYMS)
                or (k_lbl in HEAVY_VEHICLE_GROUP and c_lbl in HEAVY_VEHICLE_GROUP)
                or (k_lbl in TWO_WHEELER_GROUP and c_lbl in TWO_WHEELER_GROUP)
            )
            if same_or_syn and iou > iou_thresh:
                suppressed = True
                break
            if (k_lbl == "road_obstacle" or c_lbl == "road_obstacle") and iou > 0.38:
                suppressed = True
                break
            if {k_lbl, c_lbl} == {"person", "motorcycle"} and iou > 0.72:
                # Keep higher-confidence label when rider & bike boxes are nearly identical
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)
    return kept


class SemanticRoadVerifier:
    """Uses YOLO26n-Sem (Cityscapes 19-class) to filter background/sky/vegetation false alarms."""

    def __init__(self, model_path: Optional[str] = None, imgsz: int = 256) -> None:
        self.imgsz = imgsz
        self.model = None
        self.model_path = model_path
        if model_path and os.path.exists(model_path):
            from ultralytics import YOLO

            self.model = YOLO(model_path)

    @property
    def available(self) -> bool:
        return self.model is not None

    def predict_mask(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        if self.model is None:
            return None
        res = self.model.predict(frame_bgr, imgsz=self.imgsz, verbose=False)[0]
        if getattr(res, "semantic_mask", None) is None:
            return None
        mask = res.semantic_mask.data.cpu().numpy()
        if mask.ndim == 3:
            mask = mask[0]
        return mask.astype(np.uint8)

    def verify_box(
        self,
        sem_mask: Optional[np.ndarray],
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        label: str,
        conf: float,
        frame_w: Optional[int] = None,
        frame_h: Optional[int] = None,
    ) -> Tuple[bool, str]:
        """Validate a 2D box against semantic segmentation classes."""
        if sem_mask is None:
            return True, "ok"
        h, w = sem_mask.shape[:2]
        sx = (w / float(frame_w)) if frame_w and frame_w > 0 else 1.0
        sy = (h / float(frame_h)) if frame_h and frame_h > 0 else 1.0
        cx1, cy1 = max(0, int(x1 * sx)), max(0, int(y1 * sy))
        cx2, cy2 = min(w, int(x2 * sx)), min(h, int(y2 * sy))
        if cx2 <= cx1 or cy2 <= cy1:
            return False, "empty_box"

        patch = sem_mask[cy1:cy2, cx1:cx2]
        total = float(patch.size)
        if total <= 0:
            return True, "ok"

        bg_ratio = float(np.isin(patch, list(SEM_BACKGROUND_IDS)).sum()) / total
        road_ratio = float(np.isin(patch, list(SEM_ROAD_SURFACE_IDS)).sum()) / total
        fg_ratio = float(np.isin(patch, list(SEM_FOREGROUND_OBSTACLE_IDS)).sum()) / total

        # High-confidence detections (>= 0.65) are trusted unless overwhelmingly sky/vegetation
        if bg_ratio >= 0.80 and fg_ratio < 0.05 and conf < 0.72:
            return False, f"sem_sky_veg({bg_ratio:.2f})"

        if conf < 0.60 and bg_ratio >= 0.62 and fg_ratio < 0.12:
            return False, f"sem_bg({bg_ratio:.2f})"

        if label == "road_obstacle":
            if conf < 0.58 and (bg_ratio + road_ratio) >= 0.86 and fg_ratio < 0.08:
                return False, "sem_empty_road_obstacle"
        elif label in ("car", "truck", "bus", "motorcycle", "bicycle", "person"):
            if conf < 0.44 and road_ratio >= 0.80 and fg_ratio < 0.05:
                return False, "sem_flat_road_shadow"

        return True, "ok"


class DepthSceneVerifier:
    """Uses YOLO26n-Depth for fast metric depth checking and distance calibration."""

    def __init__(self, model_path: Optional[str] = None, imgsz: int = 384) -> None:
        self.imgsz = imgsz
        self.model = None
        self.model_path = model_path
        if model_path and os.path.exists(model_path):
            from ultralytics import YOLO

            self.model = YOLO(model_path)

    @property
    def available(self) -> bool:
        return self.model is not None

    def predict_depth_map(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        if self.model is None:
            return None
        res = self.model.predict(frame_bgr, imgsz=self.imgsz, verbose=False)[0]
        if getattr(res, "depth", None) is None:
            return None
        dmap = res.depth.data.cpu().numpy()
        if dmap.ndim == 3:
            dmap = dmap[0]
        return dmap.astype(np.float32)

    def verify_and_calibrate(
        self,
        depth_map: Optional[np.ndarray],
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        pinhole_dist_m: float,
        conf: float,
        frame_w: Optional[int] = None,
        frame_h: Optional[int] = None,
        scale_cal: float = 1.0,
    ) -> Tuple[bool, float, str]:
        """Cross-check bounding box against predicted depth and fuse close/mid metric range."""
        dmap = _normalize_depth_2d(depth_map)
        if dmap is None:
            return True, pinhole_dist_m, "ok"

        h, w = dmap.shape
        eff_w = max(1, int(frame_w)) if frame_w and frame_w > 0 else w
        eff_h = max(1, int(frame_h)) if frame_h and frame_h > 0 else h
        if x2 <= x1 or y2 <= y1 or x2 <= 0 or y2 <= 0 or x1 >= eff_w or y1 >= eff_h:
            return True, pinhole_dist_m, "ok"

        cx1 = max(0.0, min(float(eff_w), float(x1)))
        cy1 = max(0.0, min(float(eff_h), float(y1)))
        cx2 = max(0.0, min(float(eff_w), float(x2)))
        cy2 = max(0.0, min(float(eff_h), float(y2)))
        if cx2 <= cx1 or cy2 <= cy1:
            return True, pinhole_dist_m, "ok"

        sx = w / float(eff_w)
        sy = h / float(eff_h)
        mx1, my1, mx2, my2 = cx1 * sx, cy1 * sy, cx2 * sx, cy2 * sy
        bw = max(1.0, mx2 - mx1)
        bh = max(1.0, my2 - my1)
        # Sample central 60% of the box to avoid background corners
        ix1 = max(0, int(mx1 + 0.2 * bw))
        iy1 = max(0, int(my1 + 0.2 * bh))
        ix2 = min(w, int(mx2 - 0.2 * bw))
        iy2 = min(h, int(my2 - 0.2 * bh))
        if ix2 <= ix1 or iy2 <= iy1:
            ix1, iy1, ix2, iy2 = max(0, int(mx1)), max(0, int(my1)), min(w, int(mx2)), min(h, int(my2))
        if ix2 <= ix1 or iy2 <= iy1:
            return True, pinhole_dist_m, "ok"

        patch = dmap[iy1:iy2, ix1:ix2]
        valid = patch[np.isfinite(patch)]
        if valid.size == 0:
            return True, pinhole_dist_m, "ok"
        core_d = float(np.percentile(valid, 35)) * max(0.3, float(scale_cal))

        # If a low-conf box claims to be close (<=16m) or floats in upper frame, yet depth is far (>=19.5m) -> reject
        if conf < 0.48 and pinhole_dist_m <= 16.0 and core_d >= 19.5 and (my1 / max(h, 1)) < 0.35:
            return False, pinhole_dist_m, f"depth_far_mismatch({core_d:.1f}m)"

        # YOLO26n-depth saturates around ~22m, so blend only in reliable near/mid range (<= 16m)
        if core_d <= 15.5 and pinhole_dist_m <= 30.0:
            w_n = 0.55 if core_d <= 12.0 else 0.55 * max(0.0, (24.0 - core_d) / 12.0)
            calibrated = round(max(1.5, (1.0 - w_n) * pinhole_dist_m + w_n * core_d), 1)
            return True, calibrated, "ok"

        return True, pinhole_dist_m, "ok"


@dataclass
class _TrackState:
    track_id: int
    label: str
    bbox: Tuple[int, int, int, int]
    cx_norm: float
    cy_norm: float
    ema_h_ratio: float
    ema_dist_m: float
    conf: float
    hits: int
    age: int
    missed: int
    vx_norm: float = 0.0
    vy_norm: float = 0.0
    looming_rate: float = 0.0
    kalman: Optional[KalmanDistanceFilter1D] = None
    relative_speed_mps: float = 0.0
    distance_std_m: float = 0.0


@dataclass
class TrackedCandidate:
    track_id: int
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    confirmed: bool
    hits: int
    ema_h_ratio: float
    ema_dist_m: float
    looming_rate: float
    relative_speed_mps: float = 0.0
    distance_std_m: float = 0.0


class TemporalBoxTracker:
    """Two-stage IoU + velocity tracker with 1D Kalman distance/velocity filtering."""

    def __init__(self, max_missed: int = 3, iou_match_thresh: float = 0.25) -> None:
        self.max_missed = max_missed
        self.iou_match_thresh = iou_match_thresh
        self._next_id = 1
        self._tracks: List[_TrackState] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def update(
        self,
        detections: List[Tuple],
        width: int,
        height: int,
        dt_sec: float,
    ) -> List[TrackedCandidate]:
        """Update tracks with (label, conf, xyxy, dist_m[, obs_sigma_m]) and return tracked candidates."""
        dt = max(dt_sec, 1e-3)
        for t in self._tracks:
            t.age += 1
            t.missed += 1

        # Greedy matching by highest confidence (high-conf first, then low-conf)
        ordered_indices = sorted(range(len(detections)), key=lambda i: detections[i][1], reverse=True)
        matched_tracks: set = set()
        results: List[Optional[TrackedCandidate]] = [None] * len(detections)

        for idx in ordered_indices:
            item = detections[idx]
            label, conf, bbox, dist_m = item[0], item[1], item[2], item[3]
            obs_sigma = float(item[4]) if len(item) >= 5 else max(0.8, 0.06 * float(dist_m))
            x1, y1, x2, y2 = bbox
            cx_norm = 0.5 * (x1 + x2) / max(width, 1)
            cy_norm = 0.5 * (y1 + y2) / max(height, 1)
            h_ratio = max(0.001, (y2 - y1) / max(height, 1))

            best_t: Optional[_TrackState] = None
            best_score = 0.0

            for t in self._tracks:
                if t.track_id in matched_tracks:
                    continue
                same_group = (
                    t.label == label
                    or (t.label in HEAVY_VEHICLE_GROUP and label in HEAVY_VEHICLE_GROUP)
                    or (t.label in TWO_WHEELER_GROUP and label in TWO_WHEELER_GROUP)
                )
                if not same_group:
                    continue

                # Predict shifted box using velocity
                pred_dx = t.vx_norm * dt * width
                pred_dy = t.vy_norm * dt * height
                pred_box = (
                    int(t.bbox[0] + pred_dx),
                    int(t.bbox[1] + pred_dy),
                    int(t.bbox[2] + pred_dx),
                    int(t.bbox[3] + pred_dy),
                )
                iou = max(iou_xyxy(t.bbox, bbox), iou_xyxy(pred_box, bbox))
                dist_norm = ((cx_norm - t.cx_norm) ** 2 + (cy_norm - t.cy_norm) ** 2) ** 0.5
                if iou >= self.iou_match_thresh or dist_norm <= 0.08:
                    score = iou + max(0.0, 0.12 - dist_norm)
                    if score > best_score:
                        best_score = score
                        best_t = t

            if best_t is not None:
                matched_tracks.add(best_t.track_id)
                prev_h = best_t.ema_h_ratio
                best_t.vx_norm = 0.5 * best_t.vx_norm + 0.5 * ((cx_norm - best_t.cx_norm) / dt)
                best_t.vy_norm = 0.5 * best_t.vy_norm + 0.5 * ((cy_norm - best_t.cy_norm) / dt)
                best_t.cx_norm = cx_norm
                best_t.cy_norm = cy_norm
                best_t.bbox = bbox
                best_t.label = label if conf >= best_t.conf else best_t.label
                best_t.conf = 0.4 * best_t.conf + 0.6 * conf
                best_t.ema_h_ratio = 0.45 * best_t.ema_h_ratio + 0.55 * h_ratio
                if best_t.kalman is None:
                    best_t.kalman = KalmanDistanceFilter1D(best_t.ema_dist_m, 0.0)
                k_dist, k_vel, k_std = best_t.kalman.predict_and_update(dist_m, dt, obs_sigma_m=obs_sigma)
                best_t.ema_dist_m = k_dist
                best_t.relative_speed_mps = k_vel
                best_t.distance_std_m = k_std
                best_t.looming_rate = (best_t.ema_h_ratio - prev_h) / dt
                best_t.hits += 1
                best_t.missed = 0
                track = best_t
            else:
                kf = KalmanDistanceFilter1D(dist_m, 0.0)
                track = _TrackState(
                    track_id=self._next_id,
                    label=label,
                    bbox=bbox,
                    cx_norm=cx_norm,
                    cy_norm=cy_norm,
                    ema_h_ratio=h_ratio,
                    ema_dist_m=float(dist_m),
                    conf=conf,
                    hits=1,
                    age=1,
                    missed=0,
                    kalman=kf,
                    relative_speed_mps=0.0,
                    distance_std_m=obs_sigma,
                )
                self._next_id += 1
                self._tracks.append(track)
                matched_tracks.add(track.track_id)

            # Confirmation rules: high-conf close targets confirm immediately; low-conf/far need >=2 frames
            is_far_or_low = (conf < 0.46) or (h_ratio < 0.028) or (label == "road_obstacle" and conf < 0.55)
            min_hits = 2 if is_far_or_low else 1
            if conf < 0.24:
                min_hits = 3
            confirmed = track.hits >= min_hits

            results[idx] = TrackedCandidate(
                track_id=track.track_id,
                label=track.label,
                confidence=conf,
                bbox=bbox,
                confirmed=confirmed,
                hits=track.hits,
                ema_h_ratio=round(track.ema_h_ratio, 4),
                ema_dist_m=round(track.ema_dist_m, 1),
                looming_rate=round(track.looming_rate, 4),
                relative_speed_mps=round(track.relative_speed_mps, 2),
                distance_std_m=round(track.distance_std_m, 2),
            )

        self._tracks = [t for t in self._tracks if t.missed <= self.max_missed]
        return [r for r in results if r is not None]
