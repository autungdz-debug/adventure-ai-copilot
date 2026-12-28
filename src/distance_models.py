"""Multi-cue distance diagnosis models and 1D Kalman distance/velocity filter."""

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Dict, List, Optional, Tuple
import numpy as np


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

REAL_WIDTH_METERS: Dict[str, float] = {
    "person": 0.52,
    "bicycle": 0.65,
    "motorcycle": 0.78,
    "car": 1.78,
    "bus": 2.50,
    "truck": 2.35,
    "cat": 0.25,
    "dog": 0.32,
    "horse": 0.65,
    "sheep": 0.45,
    "cow": 0.75,
    "traffic light": 0.32,
    "stop sign": 0.75,
    "traffic sign": 0.75,
    "road sign": 0.75,
    "traffic cone": 0.36,
    "road barrier": 1.50,
    "bollard": 0.22,
    "pothole": 0.90,
    "rock": 0.85,
    "road_obstacle": 0.85,
}

GROUND_CONTACT_LABELS = {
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


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _normalize_depth_2d(depth_map: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Convert (H, W), (1, H, W), (H, W, 1), (1, 1, H, W), or (1, H, W, 1) to contiguous float32 (H, W)."""
    if depth_map is None:
        return None
    arr = np.asarray(depth_map)
    if arr.size == 0 or arr.ndim < 2 or arr.ndim > 4:
        return None
    if arr.ndim == 2:
        d2 = arr
    elif arr.ndim == 3:
        if arr.shape[0] == 1:
            d2 = arr[0]
        elif arr.shape[2] == 1:
            d2 = arr[:, :, 0]
        else:
            return None
    else:  # arr.ndim == 4
        if arr.shape[0] == 1 and arr.shape[1] == 1:
            d2 = arr[0, 0]
        elif arr.shape[0] == 1 and arr.shape[3] == 1:
            d2 = arr[0, :, :, 0]
        else:
            return None
    if d2.ndim != 2 or d2.shape[0] < 2 or d2.shape[1] < 2:
        return None
    return np.ascontiguousarray(d2, dtype=np.float32)


def estimate_aspect_focal_norm(frame_w: int, frame_h: int, base_focal_norm: float = 0.85) -> float:
    """Compute rotation-invariant isotropic focal norm scaled by sqrt(W / H)."""
    if frame_w <= 0 or frame_h <= 0:
        return base_focal_norm
    aspect = _clamp(frame_w / float(frame_h), 0.35, 2.50)
    return _clamp(base_focal_norm * math.sqrt(aspect), 0.50, 1.35)


@dataclass
class DistanceEstimate:
    distance_m: float
    raw_pinhole_m: float
    geo_distance_m: float
    neural_distance_m: Optional[float]
    ground_distance_m: Optional[float]
    relative_speed_mps: float = 0.0
    uncertainty_m: float = 0.0
    source: str = "GEO_CAL"


class KalmanDistanceFilter1D:
    """1D constant-velocity Kalman filter over [distance_m, relative_speed_mps] with innovation gating."""

    def __init__(self, initial_dist_m: float, initial_vel_mps: float = 0.0) -> None:
        self.d = _clamp(float(initial_dist_m), 1.5, 130.0)
        self.v_rel = _clamp(float(initial_vel_mps), -45.0, 45.0)
        init_sigma = max(1.0, 0.05 * self.d)
        self.P = np.array([[init_sigma * init_sigma, 0.0], [0.0, 64.0]], dtype=np.float64)
        self._outlier_streak = 0

    def predict_and_update(
        self,
        obs_dist_m: float,
        dt_sec: float,
        obs_sigma_m: float = 1.5,
    ) -> Tuple[float, float, float]:
        dt = _clamp(float(dt_sec), 1e-3, 2.0)
        obs = _clamp(float(obs_dist_m), 1.5, 130.0)
        sigma = max(0.35, float(obs_sigma_m))

        # Constant-velocity prediction
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        d_pred = self.d + self.v_rel * dt
        v_pred = self.v_rel

        sigma_a = 3.5
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        Q = np.array(
            [
                [0.25 * dt4 * (sigma_a ** 2) + 0.02 * dt, 0.5 * dt3 * (sigma_a ** 2)],
                [0.5 * dt3 * (sigma_a ** 2), dt2 * (sigma_a ** 2) + 0.25 * dt],
            ],
            dtype=np.float64,
        )
        P_pred = F @ self.P @ F.T + Q

        innov = obs - d_pred
        gate = max(12.0, 0.45 * max(d_pred, 1.5))

        if abs(innov) > gate:
            self._outlier_streak += 1
            if self._outlier_streak >= 2:
                # Persistent step shift -> re-initialize filter cleanly
                self.d = obs
                self.v_rel = 0.0
                self.P = np.array([[sigma * sigma, 0.0], [0.0, 12.0]], dtype=np.float64)
                self._outlier_streak = 0
                return float(self.d), float(self.v_rel), float(math.sqrt(max(self.P[0, 0], 1e-4)))
            # Single-frame outlier -> heavily inflate measurement variance R
            r_var = (sigma * 8.0) ** 2
        else:
            self._outlier_streak = 0
            r_var = sigma * sigma

        s_var = float(P_pred[0, 0] + r_var)
        k0 = float(P_pred[0, 0] / max(s_var, 1e-6))
        k1 = float(P_pred[1, 0] / max(s_var, 1e-6))

        self.d = _clamp(d_pred + k0 * innov, 1.5, 130.0)
        self.v_rel = _clamp(v_pred + k1 * innov, -45.0, 45.0)

        # Joseph-like covariance update for 1D measurement H = [1, 0]
        p00 = (1.0 - k0) * P_pred[0, 0]
        p01 = (1.0 - k0) * P_pred[0, 1]
        p10 = P_pred[1, 0] - k1 * P_pred[0, 0]
        p11 = P_pred[1, 1] - k1 * P_pred[0, 1]
        self.P = np.array(
            [
                [max(1e-4, p00), 0.5 * (p01 + p10)],
                [0.5 * (p01 + p10), max(1e-3, p11)],
            ],
            dtype=np.float64,
        )

        std_m = math.sqrt(max(float(self.P[0, 0]), 1e-4))
        return float(self.d), float(self.v_rel), float(std_m)


class DistanceDiagnosisEngine:
    """Multi-cue distance engine: aspect-aware pinhole + width-occlusion + ground-plane + neural depth."""

    def __init__(self, horizon_y_norm: float = 0.36, camera_height_m: float = 1.25) -> None:
        self.default_horizon_y_norm = _clamp(float(horizon_y_norm), 0.28, 0.44)
        self.horizon_y_norm = self.default_horizon_y_norm
        self.camera_height_m = max(0.4, float(camera_height_m))

        # Online MiDaS inverse-depth linear scale-shift state: d_inv = a * raw + b
        self._midas_a: Optional[float] = None
        self._midas_b: float = 0.0
        self._midas_anchors: Deque[Tuple[float, float]] = deque(maxlen=48)
        # Online EMA scale calibration for low-res yolo26n-depth maps
        self._yolo_depth_scale: float = 1.0
        self._yolo_depth_calibrated: bool = False

    def reset(self) -> None:
        self.horizon_y_norm = self.default_horizon_y_norm
        self._midas_a = None
        self._midas_b = 0.0
        self._midas_anchors.clear()
        self._yolo_depth_scale = 1.0
        self._yolo_depth_calibrated = False

    def calibrate_yolo_depth_frame(
        self,
        detections: List[Tuple[str, float, Tuple[int, int, int, int]]],
        depth_map: Optional[np.ndarray],
        frame_w: int,
        frame_h: int,
    ) -> float:
        """Update online EMA scale factor aligning low-res yolo26n-depth to unclipped geometric anchors."""
        dmap = _normalize_depth_2d(depth_map)
        if dmap is None or not detections or frame_w <= 0 or frame_h <= 0:
            return self._yolo_depth_scale

        ratios: List[float] = []
        for label, conf, bbox in detections:
            if conf < 0.45:
                continue
            x1, y1, x2, y2 = bbox
            h_ratio = (y2 - y1) / float(frame_h)
            w_ratio = (x2 - x1) / float(frame_w)
            if h_ratio <= 0.02 or w_ratio <= 0.015:
                continue
            y1_n = y1 / float(frame_h)
            y2_n = y2 / float(frame_h)
            if y1_n <= 0.03 or y2_n >= 0.95:
                continue
            real_h = REAL_HEIGHT_METERS.get(label, 1.50)
            real_w = REAL_WIDTH_METERS.get(label, 1.40)
            expected_wh = real_w / max(real_h, 1e-3)
            obs_wh = (w_ratio * frame_w) / max(h_ratio * frame_h, 1e-4)
            if obs_wh > 1.45 * expected_wh:
                continue
            geo_est = self.estimate_box_distance(
                label, bbox, frame_w, frame_h, conf=conf, depth_map=None, depth_kind="none"
            )
            if not (3.5 <= geo_est.geo_distance_m <= 22.0):
                continue
            raw_d = self._sample_depth_box(dmap, bbox, frame_w, frame_h, percentile=35.0)
            if raw_d is not None and 1.2 <= raw_d <= 30.0:
                ratios.append(_clamp(geo_est.geo_distance_m / raw_d, 0.45, 1.40))

        if ratios:
            med_ratio = float(np.median(ratios))
            if not self._yolo_depth_calibrated:
                self._yolo_depth_scale = med_ratio
                self._yolo_depth_calibrated = True
            else:
                self._yolo_depth_scale = _clamp(0.72 * self._yolo_depth_scale + 0.28 * med_ratio, 0.45, 1.40)
        return self._yolo_depth_scale

    @staticmethod
    def _sample_depth_box(
        depth_map: Optional[np.ndarray],
        bbox: Tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
        percentile: float,
    ) -> Optional[float]:
        dmap = _normalize_depth_2d(depth_map)
        if dmap is None:
            return None
        dh, dw = dmap.shape
        fw = max(1, int(frame_w))
        fh = max(1, int(frame_h))

        x1, y1, x2, y2 = bbox
        if x2 <= x1 or y2 <= y1 or x2 <= 0 or y2 <= 0 or x1 >= fw or y1 >= fh:
            return None

        cx1 = max(0.0, min(float(fw), float(x1)))
        cy1 = max(0.0, min(float(fh), float(y1)))
        cx2 = max(0.0, min(float(fw), float(x2)))
        cy2 = max(0.0, min(float(fh), float(y2)))
        if cx2 <= cx1 or cy2 <= cy1:
            return None

        sx = dw / float(fw)
        sy = dh / float(fh)
        mx1 = cx1 * sx
        my1 = cy1 * sy
        mx2 = cx2 * sx
        my2 = cy2 * sy
        bw = max(1.0, mx2 - mx1)
        bh = max(1.0, my2 - my1)

        # Central 60% crop to resist background sky/road bleed-through
        ix1 = max(0, int(math.floor(mx1 + 0.20 * bw)))
        iy1 = max(0, int(math.floor(my1 + 0.20 * bh)))
        ix2 = min(dw, int(math.ceil(mx2 - 0.20 * bw)))
        iy2 = min(dh, int(math.ceil(my2 - 0.20 * bh)))
        if ix2 <= ix1 or iy2 <= iy1:
            ix1 = max(0, int(math.floor(mx1)))
            iy1 = max(0, int(math.floor(my1)))
            ix2 = min(dw, max(ix1 + 1, int(math.ceil(mx2))))
            iy2 = min(dh, max(iy1 + 1, int(math.ceil(my2))))
        if ix2 <= ix1 or iy2 <= iy1:
            return None

        patch = dmap[iy1:iy2, ix1:ix2]
        valid = patch[np.isfinite(patch)]
        if valid.size == 0:
            return None
        return float(np.percentile(valid, percentile))

    @staticmethod
    def _fit_scale_shift_robust(anchors: List[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
        """Fit d_inv = a * q + b robustly via 2-point RANSAC-style sampling + trimmed OLS."""
        if len(anchors) < 2:
            return None
        qs = np.array([p[0] for p in anchors], dtype=np.float64)
        ys = np.array([p[1] for p in anchors], dtype=np.float64)
        valid = np.isfinite(qs) & np.isfinite(ys) & (ys > 0.004) & (ys < 0.85)
        qs = qs[valid]
        ys = ys[valid]
        if qs.size < 2:
            return None

        q_span = float(np.max(qs) - np.min(qs))
        if q_span < 0.025:
            # Degenerate range -> median ratio with zero shift
            pos = qs > 1e-3
            if not np.any(pos):
                return None
            a_med = float(np.median(ys[pos] / qs[pos]))
            if a_med <= 0.005:
                return None
            return a_med, 0.0

        best_score = -1.0
        best_inliers = None
        n = qs.size
        # Deterministic pair evaluation (n <= ~56 -> <= ~1540 pairs, fast in numpy)
        for i in range(n):
            for j in range(i + 1, n):
                dq = qs[j] - qs[i]
                if abs(dq) < 0.02:
                    continue
                a = (ys[j] - ys[i]) / dq
                b = ys[i] - a * qs[i]
                if a <= 0.005 or a > 5.0 or abs(b) > 0.18:
                    continue
                preds = a * qs + b
                abs_err = np.abs(preds - ys)
                tol = np.maximum(0.004, 0.16 * ys)
                inliers = abs_err <= tol
                score = float(np.sum(inliers)) - 0.15 * float(np.mean(np.minimum(abs_err / np.maximum(ys, 0.02), 0.5)))
                if score > best_score:
                    best_score = score
                    best_inliers = inliers

        if best_inliers is not None and int(np.sum(best_inliers)) >= 2:
            qi = qs[best_inliers]
            yi = ys[best_inliers]
            if float(np.max(qi) - np.min(qi)) >= 0.02:
                A = np.vstack([qi, np.ones_like(qi)]).T
                a_ols, b_ols = np.linalg.lstsq(A, yi, rcond=None)[0]
                if a_ols > 0.005 and abs(b_ols) <= 0.18:
                    return float(a_ols), float(b_ols)

        # Fallback: median slope through origin
        pos = qs > 1e-3
        if np.any(pos):
            a_med = float(np.median(ys[pos] / qs[pos]))
            if a_med > 0.005:
                return a_med, 0.0
        return None

    def _collect_road_plane_anchors(
        self,
        depth_map: Optional[np.ndarray],
        f_y_norm: float,
        exclude_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
        frame_w: int = 1,
        frame_h: int = 1,
    ) -> List[Tuple[float, float]]:
        """Sample reliable road-plane (q_raw, inv_d_ground) anchors below horizon."""
        dmap = _normalize_depth_2d(depth_map)
        if dmap is None:
            return []
        dh, dw = dmap.shape
        if dh < 8 or dw < 8:
            return []

        x_lo = int(0.28 * dw)
        x_hi = max(x_lo + 1, int(0.72 * dw))
        row_mask = np.ones((dh, dw), dtype=bool)
        if exclude_boxes and frame_w > 0 and frame_h > 0:
            sx = dw / float(frame_w)
            sy = dh / float(frame_h)
            for bx1, by1, bx2, by2 in exclude_boxes:
                ix1 = max(0, int(bx1 * sx))
                iy1 = max(0, int(by1 * sy))
                ix2 = min(dw, int(bx2 * sx))
                iy2 = min(dh, int(by2 * sy))
                if ix2 > ix1 and iy2 > iy1:
                    row_mask[iy1:iy2, ix1:ix2] = False

        anchors: List[Tuple[float, float]] = []
        y_norms = (0.44, 0.50, 0.57, 0.65, 0.73, 0.81, 0.88)
        prev_q: Optional[float] = None
        mono_ok = 0
        for yn in y_norms:
            dy = yn - self.horizon_y_norm
            if dy <= 0.03:
                continue
            r = min(dh - 1, max(0, int(round(yn * (dh - 1)))))
            m = row_mask[r, x_lo:x_hi]
            if int(np.sum(m)) < max(4, (x_hi - x_lo) // 4):
                continue
            vals = dmap[r, x_lo:x_hi][m]
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            q_road = float(np.median(vals))
            inv_d = dy / max(self.camera_height_m * f_y_norm, 0.1)
            if 0.01 <= inv_d <= 0.70:
                if prev_q is not None and q_road >= prev_q - 0.01:
                    mono_ok += 1
                prev_q = q_road
                anchors.append((q_road, inv_d))

        # Accept road anchors only if depth increases monotonically toward bottom of frame
        if len(anchors) >= 3 and mono_ok >= max(1, len(anchors) // 2):
            return anchors
        return []

    def calibrate_midas_depth_map(
        self,
        midas_raw_map: Optional[np.ndarray],
        frame_w: int,
        frame_h: int,
        detection_anchors: Optional[List[Tuple[Tuple[int, int, int, int], float]]] = None,
    ) -> Optional[np.ndarray]:
        """Calibrate a full MiDaS relative inverse-depth map into metric meters [1.5 .. 110.0]."""
        dmap = _normalize_depth_2d(midas_raw_map)
        if dmap is None:
            return None
        f_y_norm = estimate_aspect_focal_norm(frame_w, frame_h)
        exclude_boxes = [b for b, _ in detection_anchors] if detection_anchors else []

        frame_anchors: List[Tuple[float, float]] = []
        if detection_anchors:
            for bbox, d_geo in detection_anchors:
                if 3.0 <= d_geo <= 40.0:
                    q_val = self._sample_depth_box(dmap, bbox, frame_w, frame_h, 50.0)
                    if q_val is not None:
                        pair = (q_val, 1.0 / d_geo)
                        frame_anchors.append(pair)
                        self._midas_anchors.append(pair)

        road_anchors = self._collect_road_plane_anchors(
            dmap, f_y_norm, exclude_boxes=exclude_boxes, frame_w=frame_w, frame_h=frame_h
        )
        combined = list(self._midas_anchors) + frame_anchors + road_anchors
        fit = self._fit_scale_shift_robust(combined)
        if fit is not None:
            a_new, b_new = fit
            if self._midas_a is None:
                self._midas_a, self._midas_b = a_new, b_new
            else:
                self._midas_a = 0.72 * self._midas_a + 0.28 * a_new
                self._midas_b = 0.72 * self._midas_b + 0.28 * b_new

        if self._midas_a is None:
            return None
        d_inv = np.maximum(self._midas_a * dmap.astype(np.float32) + self._midas_b, 0.008)
        return np.clip(1.0 / d_inv, 1.5, 110.0).astype(np.float32)

    def estimate_box_distance(
        self,
        label: str,
        bbox: Tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
        conf: float = 0.5,
        depth_map: Optional[np.ndarray] = None,
        depth_kind: str = "none",  # "none" | "yolo26_depth" | "midas_inv"
    ) -> DistanceEstimate:
        fw = max(1, int(frame_w))
        fh = max(1, int(frame_h))
        x1, y1, x2, y2 = bbox

        h_ratio = max(0.007, (y2 - y1) / float(fh))
        w_ratio = max(0.006, (x2 - x1) / float(fw))
        y1_norm = y1 / float(fh)
        y2_norm = y2 / float(fh)

        real_h = REAL_HEIGHT_METERS.get(label, 1.50)
        real_w = REAL_WIDTH_METERS.get(label, 1.40)

        # Legacy raw pinhole reference (fixed focal_norm=0.85)
        raw_pinhole = _clamp((real_h * 0.85) / max(h_ratio, 0.008), 1.5, 130.0)

        # Aspect-ratio focal compensation
        f_y_norm = estimate_aspect_focal_norm(fw, fh, base_focal_norm=0.85)
        f_x_norm = f_y_norm * (fh / float(fw))

        d_h = _clamp((real_h * f_y_norm) / h_ratio, 1.5, 130.0)
        d_w = _clamp((real_w * f_x_norm) / w_ratio, 1.5, 130.0)

        # Occlusion / edge clipping / side-profile check (pixel-space aspect ratio matches physical W/H)
        expected_wh = real_w / max(real_h, 1e-3)
        obs_wh = (w_ratio * fw) / max(h_ratio * fh, 1e-4)
        edge_clipped = (y1_norm <= 0.02) or (y2_norm >= 0.96)
        side_profile = (label in ("bus", "truck", "car")) and (obs_wh > 2.2 * expected_wh) and not edge_clipped
        vert_occluded = (edge_clipped or (obs_wh > 1.45 * expected_wh)) and not side_profile

        if side_profile:
            d_pinhole = d_h
            sigma_pinhole = 0.08 * d_h
        elif vert_occluded:
            # Height is clipped by hood/frame edge; trust width prior heavily
            d_pinhole = 0.10 * d_h + 0.90 * d_w
            sigma_pinhole = 0.06 * d_w
        else:
            # Combine height and width cues with inverse-variance weighting
            s_h = 0.085 * d_h
            s_w = 0.065 * d_w if expected_wh >= 0.4 else 0.10 * d_w
            inv_vh = 1.0 / max(s_h * s_h, 0.09)
            inv_vw = 1.0 / max(s_w * s_w, 0.09)
            d_pinhole = (inv_vh * d_h + inv_vw * d_w) / (inv_vh + inv_vw)
            sigma_pinhole = math.sqrt(1.0 / (inv_vh + inv_vw))

        # Update dynamic horizon EMA from unoccluded mid/far ground-contact objects
        if (
            label in GROUND_CONTACT_LABELS
            and not edge_clipped
            and not vert_occluded
            and conf >= 0.45
            and 10.0 <= d_pinhole <= 80.0
            and 0.10 < y2_norm < 0.90
        ):
            y_h_est = y2_norm - (self.camera_height_m * f_y_norm) / d_pinhole
            if 0.25 <= y_h_est <= 0.47:
                self.horizon_y_norm = _clamp(0.92 * self.horizon_y_norm + 0.08 * y_h_est, 0.28, 0.44)

        # Ground-plane contact projection
        d_ground: Optional[float] = None
        if label in GROUND_CONTACT_LABELS and y2_norm < 0.96:
            dy = y2_norm - self.horizon_y_norm
            if dy > 0.015:
                d_g_raw = (self.camera_height_m * f_y_norm) / dy
                if 1.5 <= d_g_raw <= 130.0:
                    d_ground = d_g_raw

        # Inverse-variance geometric fusion of pinhole and ground-plane cues
        if d_ground is not None:
            dy = y2_norm - self.horizon_y_norm
            # Taper ground weight smoothly to 0 near horizon (dy in 0.015..0.025)
            horizon_taper = _clamp((dy - 0.015) / 0.010, 0.0, 1.0)
            # Ground-plane pixel uncertainty ~0.006 normalized vertical jitter
            sigma_ground = max(0.45, d_ground * (0.0065 / max(dy, 0.015)))
            # Downweight ground plane if it strongly contradicts pinhole (e.g. steep pitch or non-flat curb)
            ratio = max(d_ground, d_pinhole) / max(min(d_ground, d_pinhole), 0.5)
            if ratio > 1.75:
                sigma_ground *= 2.5
            inv_vp = 1.0 / max(sigma_pinhole * sigma_pinhole, 0.09)
            inv_vg = (horizon_taper / max(sigma_ground * sigma_ground, 0.09)) if horizon_taper > 0.0 else 0.0
            d_geo = _clamp((inv_vp * d_pinhole + inv_vg * d_ground) / max(inv_vp + inv_vg, 1e-6), 1.5, 130.0)
            sigma_geo = math.sqrt(1.0 / max(inv_vp + inv_vg, 1e-6))
        else:
            d_geo = _clamp(d_pinhole, 1.5, 130.0)
            sigma_geo = sigma_pinhole

        # Neural depth cue
        d_neural: Optional[float] = None
        w_neural = 0.0
        source = "GEO_CAL"

        if depth_map is not None and depth_kind == "yolo26_depth":
            raw_d = self._sample_depth_box(depth_map, bbox, fw, fh, percentile=35.0)
            if raw_d is not None and 1.2 <= raw_d <= 40.0:
                cal_d = raw_d * self._yolo_depth_scale
                d_neural = _clamp(cal_d, 1.5, 40.0)
                if d_neural <= 12.0:
                    w_neural = 0.55
                elif d_neural < 24.0:
                    w_neural = 0.55 * _clamp((24.0 - d_neural) / 12.0, 0.0, 1.0)
                else:
                    w_neural = 0.0

                # Boost neural depth weight when height is partially occluded
                if (vert_occluded or (d_neural < 0.70 * d_geo and conf >= 0.35)) and d_neural <= 16.0:
                    w_neural = max(w_neural, 0.75)

                # Prevent saturated depth (~21-23m) from biasing genuinely far targets (>23m)
                if d_geo >= 22.5 and d_neural >= 19.5:
                    w_neural *= _clamp((25.0 - d_geo) / 3.5, 0.0, 1.0)

                # Guard against implausible disagreement beyond 18m (unless vertically occluded)
                if max(d_geo, d_neural) > 18.0 and not vert_occluded:
                    disagree = max(d_geo, d_neural) / max(min(d_geo, d_neural), 0.5)
                    if disagree > 2.5 and not (d_neural < 0.70 * d_geo and d_neural <= 16.0):
                        w_neural = 0.0

        elif depth_map is not None and depth_kind == "midas_inv":
            q_obj = self._sample_depth_box(depth_map, bbox, fw, fh, percentile=50.0)
            if q_obj is not None:
                if 3.0 <= d_geo <= 40.0 and not vert_occluded:
                    self._midas_anchors.append((q_obj, 1.0 / d_geo))
                road_anchors = self._collect_road_plane_anchors(
                    depth_map, f_y_norm, exclude_boxes=[bbox], frame_w=fw, frame_h=fh
                )
                combined = list(self._midas_anchors) + road_anchors
                fit = self._fit_scale_shift_robust(combined)
                if fit is not None:
                    a_new, b_new = fit
                    if self._midas_a is None:
                        self._midas_a, self._midas_b = a_new, b_new
                    else:
                        self._midas_a = 0.72 * self._midas_a + 0.28 * a_new
                        self._midas_b = 0.72 * self._midas_b + 0.28 * b_new

                if self._midas_a is not None:
                    d_inv = max(self._midas_a * q_obj + self._midas_b, 0.008)
                    z_midas = _clamp(1.0 / d_inv, 1.5, 110.0)
                    d_neural = z_midas
                    disagree = max(d_geo, z_midas) / max(min(d_geo, z_midas), 0.5)
                    if disagree <= 2.2:
                        # Inverse-depth Z uncertainty grows with Z^2; taper weight smoothly above 14m
                        w_neural = 0.45 * _clamp((42.0 - z_midas) / 28.0, 0.0, 1.0)

        if d_neural is not None and w_neural > 0.0:
            d_final = _clamp((1.0 - w_neural) * d_geo + w_neural * d_neural, 1.5, 130.0)
            sigma_neural = 0.45 + 0.03 * d_neural
            sigma_final = math.sqrt(((1.0 - w_neural) * sigma_geo) ** 2 + (w_neural * sigma_neural) ** 2)
            source = "HYBRID_DEPTH"
        else:
            d_final = d_geo
            sigma_final = sigma_geo

        return DistanceEstimate(
            distance_m=round(float(d_final), 2),
            raw_pinhole_m=round(float(raw_pinhole), 2),
            geo_distance_m=round(float(d_geo), 2),
            neural_distance_m=round(float(d_neural), 2) if d_neural is not None else None,
            ground_distance_m=round(float(d_ground), 2) if d_ground is not None else None,
            relative_speed_mps=0.0,
            uncertainty_m=round(float(max(0.35, sigma_final)), 3),
            source=source,
        )
