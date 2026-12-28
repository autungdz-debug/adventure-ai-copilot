"""Quantitative Distance Diagnosis Benchmark (Synthetic Controlled Perspective + Real-Video Diagnostics)."""

import argparse
from dataclasses import dataclass
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from safety_warning import REAL_HEIGHT_METERS, SafetyAnalyzer, estimate_distance_meters  # noqa: E402

try:
    from distance_models import (  # type: ignore
        DistanceDiagnosisEngine,
        KalmanDistanceFilter1D,
        REAL_WIDTH_METERS,
    )

    HAS_DISTANCE_MODELS = True
except ImportError:
    DistanceDiagnosisEngine = None  # type: ignore
    KalmanDistanceFilter1D = None  # type: ignore
    REAL_WIDTH_METERS = {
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
    HAS_DISTANCE_MODELS = False


SIGN_SYNONYMS = {"traffic sign", "road sign", "stop sign"}
HEAVY_VEHICLE_GROUP = {"car", "truck", "bus"}
TWO_WHEELER_GROUP = {"motorcycle", "bicycle"}

TARGET_THRESHOLDS = {
    "min_mae_reduction_pct": 40.0,
    "min_rmse_reduction_pct": 40.0,
    "min_jitter_reduction_pct": 35.0,
}


@dataclass
class SyntheticSample:
    scenario: str
    track_key: str
    frame_idx: int
    dt_sec: float
    label: str
    bbox: Tuple[int, int, int, int]
    frame_w: int
    frame_h: int
    conf: float
    d_true_m: float
    yolo_depth_map: np.ndarray
    midas_inv_map: np.ndarray


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _baseline_pinhole_distance(label: str, bbox: Tuple[int, int, int, int], frame_h: int) -> float:
    h_ratio = max(0.0, (bbox[3] - bbox[1]) / max(frame_h, 1))
    return estimate_distance_meters(label, h_ratio, focal_norm=0.85)


def _true_focal_norm(frame_w: int, frame_h: int) -> float:
    aspect = _clamp(frame_w / max(frame_h, 1), 0.35, 2.50)
    return _clamp(0.85 * math.sqrt(aspect), 0.50, 1.35)


def _build_synthetic_depth_maps(
    frame_w: int,
    frame_h: int,
    bbox: Tuple[int, int, int, int],
    d_true: float,
    f_y_true: float,
    y_horizon: float,
    h_cam: float,
    rng: np.random.Generator,
    midas_a: float = 0.25,
    midas_b: float = 0.005,
    map_w: int = 160,
    map_h: int = 160,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate realistic synthetic yolo26n-depth (metric meters) and MiDaS (relative inverse) maps."""
    ys = np.linspace(0.0, 1.0, map_h, dtype=np.float32)[:, None]
    dy = np.maximum(ys - y_horizon, 0.015)
    road_d = np.clip((h_cam * f_y_true) / dy, 1.5, 110.0)
    road_d[ys[:, 0] <= y_horizon + 0.01, :] = 60.0

    # YOLO26n-depth saturates around ~22m and has background road/sky bleed near bbox edges
    yolo_d = np.clip(road_d, 1.5, 22.8) + rng.normal(0.0, 0.35, size=(map_h, map_w)).astype(np.float32)
    yolo_d = np.clip(yolo_d, 1.4, 24.0).astype(np.float32)

    # MiDaS relative inverse depth: d_inv = a * raw + b -> raw = (1/d - b) / a
    raw_road = np.clip(((1.0 / road_d) - midas_b) / midas_a, 0.0, 1.0)
    midas_raw = np.repeat(raw_road, map_w, axis=1).astype(np.float32)
    midas_raw += rng.normal(0.0, 0.004, size=(map_h, map_w)).astype(np.float32)

    bx1 = int(np.clip(bbox[0] / max(frame_w, 1) * map_w, 0, map_w - 1))
    by1 = int(np.clip(bbox[1] / max(frame_h, 1) * map_h, 0, map_h - 1))
    bx2 = int(np.clip(bbox[2] / max(frame_w, 1) * map_w, bx1 + 1, map_w))
    by2 = int(np.clip(bbox[3] / max(frame_h, 1) * map_h, by1 + 1, map_h))

    bw = max(1, bx2 - bx1)
    bh = max(1, by2 - by1)
    # Outer bbox margin gets partial background bleed-through (simulating motorcycles/pedestrians)
    bg_bleed_d = min(23.5, d_true * 1.65)
    yolo_d[by1:by2, bx1:bx2] = bg_bleed_d + rng.normal(0.0, 0.4, size=(by2 - by1, bx2 - bx1)).astype(np.float32)

    cx1 = int(bx1 + 0.16 * bw)
    cy1 = int(by1 + 0.16 * bh)
    cx2 = max(cx1 + 1, int(bx2 - 0.16 * bw))
    cy2 = max(cy1 + 1, int(by2 - 0.16 * bh))
    core_yolo_d = min(22.3, d_true) if d_true > 20.5 else d_true
    yolo_d[cy1:cy2, cx1:cx2] = np.clip(
        core_yolo_d + rng.normal(0.0, 0.30, size=(cy2 - cy1, cx2 - cx1)).astype(np.float32),
        1.4,
        23.8,
    )

    obj_raw = float(np.clip(((1.0 / max(d_true, 1.5)) - midas_b) / midas_a, 0.0, 1.0))
    midas_raw[cy1:cy2, cx1:cx2] = np.clip(
        obj_raw + rng.normal(0.0, 0.005, size=(cy2 - cy1, cx2 - cx1)).astype(np.float32),
        0.0,
        1.0,
    )
    return yolo_d, np.clip(midas_raw, 0.0, 1.0).astype(np.float32)


def generate_synthetic_suite(quick: bool = False, seed: int = 42) -> List[SyntheticSample]:
    """Generate deterministic controlled 3D perspective scenarios with known ground-truth d_true."""
    rng = np.random.default_rng(seed)
    samples: List[SyntheticSample] = []
    y_horizon = 0.36
    h_cam = 1.25
    dt_sec = 0.10

    def add_track(
        scenario: str,
        track_key: str,
        label: str,
        frame_w: int,
        frame_h: int,
        d_start: float,
        d_end: float,
        n_frames: int,
        h_noise_std: float,
        w_noise_std: float,
        y_noise_std: float,
        cx_norm: float = 0.50,
        clip_mode: str = "none",
        conf: float = 0.82,
    ) -> None:
        f_y = _true_focal_norm(frame_w, frame_h)
        f_x = f_y * (frame_h / max(frame_w, 1))
        real_h = REAL_HEIGHT_METERS.get(label, 1.55)
        real_w = REAL_WIDTH_METERS.get(label, 1.78)
        dists = np.linspace(d_start, d_end, n_frames)

        for idx, d_true in enumerate(dists):
            d_t = float(d_true)
            h_true_norm = (real_h * f_y) / d_t
            w_true_norm = (real_w * f_x) / d_t
            y_bottom_true = y_horizon + (h_cam * f_y) / d_t

            h_obs = h_true_norm * (1.0 + float(rng.normal(0.0, h_noise_std)))
            w_obs = w_true_norm * (1.0 + float(rng.normal(0.0, w_noise_std)))
            y_bot = y_bottom_true + float(rng.normal(0.0, y_noise_std))

            if clip_mode == "hood_bottom":
                # Ego hood / bottom edge clips lower ~42% of target height while width remains intact
                h_obs = h_obs * 0.56
                y_bot = min(0.99, max(0.965, y_bot))
            elif clip_mode == "top_edge":
                # Tall vehicle / close bridge clips top edge
                y_top = 0.005
                y_bot = _clamp(y_bot, 0.25, 0.94)
                h_obs = max(0.04, (y_bot - y_top) * 0.62)

            h_obs = _clamp(h_obs, 0.010, 0.92)
            w_obs = _clamp(w_obs, 0.008, 0.85)
            y_bot = _clamp(y_bot, y_horizon + 0.018, 0.992)
            y_top = max(0.0, y_bot - h_obs)
            x1 = int(round(_clamp(cx_norm - 0.5 * w_obs, 0.01, 0.98) * frame_w))
            x2 = int(round(_clamp(cx_norm + 0.5 * w_obs, 0.02, 0.99) * frame_w))
            y1 = int(round(y_top * frame_h))
            y2 = int(round(y_bot * frame_h))
            x2 = max(x1 + 2, x2)
            y2 = max(y1 + 2, y2)

            yolo_d, midas_inv = _build_synthetic_depth_maps(
                frame_w, frame_h, (x1, y1, x2, y2), d_t, f_y, y_horizon, h_cam, rng
            )
            samples.append(
                SyntheticSample(
                    scenario=scenario,
                    track_key=track_key,
                    frame_idx=idx,
                    dt_sec=dt_sec,
                    label=label,
                    bbox=(x1, y1, x2, y2),
                    frame_w=frame_w,
                    frame_h=frame_h,
                    conf=conf,
                    d_true_m=d_t,
                    yolo_depth_map=yolo_d,
                    midas_inv_map=midas_inv,
                )
            )

    n_long = 14 if quick else 26
    n_short = 10 if quick else 18

    # 1. Landscape 1280x720 approaching vehicles with realistic detector bbox jitter
    add_track("landscape_1280x720", "land_car", "car", 1280, 720, 62.0, 6.0, n_long, 0.075, 0.035, 0.004, 0.50)
    add_track("landscape_1280x720", "land_truck", "truck", 1280, 720, 78.0, 11.0, n_long, 0.075, 0.035, 0.004, 0.54)
    add_track("landscape_1280x720", "land_moto", "motorcycle", 1280, 720, 38.0, 4.5, n_short, 0.085, 0.045, 0.004, 0.46)

    # 2. Portrait 720x1280 (Tam Dao smartphone orientation: legacy focal_norm=0.85 overestimates!)
    add_track("portrait_720x1280", "port_car", "car", 720, 1280, 52.0, 5.5, n_long, 0.070, 0.035, 0.004, 0.50)
    add_track("portrait_720x1280", "port_moto", "motorcycle", 720, 1280, 34.0, 4.0, n_short, 0.080, 0.045, 0.004, 0.48)
    add_track("portrait_720x1280", "port_person", "person", 720, 1280, 26.0, 3.8, n_short, 0.075, 0.050, 0.004, 0.55)

    # 3. Top/bottom-edge & hood-occluded trajectories
    add_track(
        "occluded_edges",
        "occ_hood_car",
        "car",
        1280,
        720,
        14.0,
        4.2,
        n_short,
        0.060,
        0.030,
        0.003,
        0.51,
        clip_mode="hood_bottom",
    )
    add_track(
        "occluded_edges",
        "occ_port_car",
        "car",
        720,
        1280,
        13.5,
        4.0,
        n_short,
        0.060,
        0.030,
        0.003,
        0.49,
        clip_mode="hood_bottom",
    )
    add_track(
        "occluded_edges",
        "occ_top_bus",
        "bus",
        1280,
        720,
        16.0,
        5.5,
        n_short,
        0.065,
        0.035,
        0.004,
        0.52,
        clip_mode="top_edge",
    )

    # 4. Near-range 3..18m with noisy bbox silhouettes + synthetic depth maps
    add_track("near_range_3_18m", "near_moto", "motorcycle", 720, 1280, 18.0, 3.2, n_short, 0.10, 0.05, 0.005, 0.49)
    add_track("near_range_3_18m", "near_person", "person", 1280, 720, 16.5, 3.0, n_short, 0.10, 0.06, 0.005, 0.53)
    add_track("near_range_3_18m", "near_car", "car", 1280, 720, 18.0, 3.5, n_short, 0.08, 0.04, 0.004, 0.50)

    return samples


def _compute_metrics(records: List[Tuple[str, float, float]]) -> Dict[str, Any]:
    """Compute MAE, RMSE, % within ±15%, and temporal jitter MAD/STD(Δerr) from (track_key, pred, true)."""
    if not records:
        return {
            "samples": 0,
            "mae_m": 0.0,
            "rmse_m": 0.0,
            "pct_within_15": 0.0,
            "jitter_mad_m": 0.0,
            "jitter_std_m": 0.0,
        }

    preds = np.array([r[1] for r in records], dtype=np.float64)
    trues = np.array([r[2] for r in records], dtype=np.float64)
    abs_err = np.abs(preds - trues)
    rel_ok = abs_err <= (0.15 * np.maximum(trues, 1e-3))

    by_track: Dict[str, List[float]] = {}
    for trk, pred, true in records:
        by_track.setdefault(trk, []).append(pred - true)

    delta_errs: List[float] = []
    for errs in by_track.values():
        if len(errs) >= 2:
            arr = np.diff(np.array(errs, dtype=np.float64))
            delta_errs.extend(arr.tolist())

    if delta_errs:
        de = np.array(delta_errs, dtype=np.float64)
        jitter_mad = float(np.median(np.abs(de)))
        jitter_std = float(np.std(de))
    else:
        jitter_mad = 0.0
        jitter_std = 0.0

    return {
        "samples": int(len(records)),
        "mae_m": round(float(np.mean(abs_err)), 3),
        "rmse_m": round(float(np.sqrt(np.mean((preds - trues) ** 2))), 3),
        "pct_within_15": round(float(np.mean(rel_ok) * 100.0), 2),
        "jitter_mad_m": round(jitter_mad, 3),
        "jitter_std_m": round(jitter_std, 3),
    }


def run_synthetic_benchmark(quick: bool = False) -> Dict[str, Any]:
    samples = generate_synthetic_suite(quick=quick)
    by_track: Dict[str, List[SyntheticSample]] = {}
    for s in samples:
        by_track.setdefault(s.track_key, []).append(s)

    model_records: Dict[str, List[Tuple[str, float, float]]] = {"baseline_pinhole": []}
    scenario_records: Dict[str, Dict[str, List[Tuple[str, float, float]]]] = {}

    if HAS_DISTANCE_MODELS:
        for mname in ("calibrated_geometry", "yolo26n_depth", "midas_calibrated", "hybrid_kalman"):
            model_records[mname] = []

    for trk_key, trk_samples in by_track.items():
        trk_samples.sort(key=lambda x: x.frame_idx)
        eng_geo = DistanceDiagnosisEngine() if HAS_DISTANCE_MODELS else None
        eng_yolo = DistanceDiagnosisEngine() if HAS_DISTANCE_MODELS else None
        eng_midas = DistanceDiagnosisEngine() if HAS_DISTANCE_MODELS else None
        eng_hyb = DistanceDiagnosisEngine() if HAS_DISTANCE_MODELS else None
        kf: Any = None

        for s in trk_samples:
            sc_map = scenario_records.setdefault(s.scenario, {})
            d_base = _baseline_pinhole_distance(s.label, s.bbox, s.frame_h)
            model_records["baseline_pinhole"].append((trk_key, d_base, s.d_true_m))
            sc_map.setdefault("baseline_pinhole", []).append((trk_key, d_base, s.d_true_m))

            if HAS_DISTANCE_MODELS and eng_geo and eng_yolo and eng_midas and eng_hyb:
                est_geo = eng_geo.estimate_box_distance(
                    s.label, s.bbox, s.frame_w, s.frame_h, conf=s.conf, depth_map=None, depth_kind="none"
                )
                d_geo = float(est_geo.geo_distance_m)
                model_records["calibrated_geometry"].append((trk_key, d_geo, s.d_true_m))
                sc_map.setdefault("calibrated_geometry", []).append((trk_key, d_geo, s.d_true_m))

                est_yolo = eng_yolo.estimate_box_distance(
                    s.label,
                    s.bbox,
                    s.frame_w,
                    s.frame_h,
                    conf=s.conf,
                    depth_map=s.yolo_depth_map,
                    depth_kind="yolo26_depth",
                )
                d_yolo = float(est_yolo.distance_m)
                model_records["yolo26n_depth"].append((trk_key, d_yolo, s.d_true_m))
                sc_map.setdefault("yolo26n_depth", []).append((trk_key, d_yolo, s.d_true_m))

                est_midas = eng_midas.estimate_box_distance(
                    s.label,
                    s.bbox,
                    s.frame_w,
                    s.frame_h,
                    conf=s.conf,
                    depth_map=s.midas_inv_map,
                    depth_kind="midas_inv",
                )
                d_midas = float(est_midas.distance_m)
                model_records["midas_calibrated"].append((trk_key, d_midas, s.d_true_m))
                sc_map.setdefault("midas_calibrated", []).append((trk_key, d_midas, s.d_true_m))

                est_hyb = eng_hyb.estimate_box_distance(
                    s.label,
                    s.bbox,
                    s.frame_w,
                    s.frame_h,
                    conf=s.conf,
                    depth_map=s.yolo_depth_map,
                    depth_kind="yolo26_depth",
                )
                if kf is None:
                    kf = KalmanDistanceFilter1D(est_hyb.distance_m, 0.0)
                    d_hyb = float(est_hyb.distance_m)
                else:
                    obs_sigma = max(0.6, float(getattr(est_hyb, "uncertainty_m", 1.2) or 1.2))
                    d_hyb, _, _ = kf.predict_and_update(est_hyb.distance_m, s.dt_sec, obs_sigma_m=obs_sigma)
                    d_hyb = float(_clamp(d_hyb, 1.5, 130.0))

                model_records["hybrid_kalman"].append((trk_key, d_hyb, s.d_true_m))
                sc_map.setdefault("hybrid_kalman", []).append((trk_key, d_hyb, s.d_true_m))

    models_summary = {name: _compute_metrics(recs) for name, recs in model_records.items()}
    scenarios_summary = {
        sc: {mname: _compute_metrics(recs) for mname, recs in mmap.items()}
        for sc, mmap in scenario_records.items()
    }

    improvements: Dict[str, Any] = {}
    thresholds_passed = False
    if HAS_DISTANCE_MODELS and "hybrid_kalman" in models_summary:
        b = models_summary["baseline_pinhole"]
        h = models_summary["hybrid_kalman"]
        mae_red = ((b["mae_m"] - h["mae_m"]) / max(b["mae_m"], 1e-6)) * 100.0
        rmse_red = ((b["rmse_m"] - h["rmse_m"]) / max(b["rmse_m"], 1e-6)) * 100.0
        jit_mad_red = ((b["jitter_mad_m"] - h["jitter_mad_m"]) / max(b["jitter_mad_m"], 1e-6)) * 100.0
        jit_std_red = ((b["jitter_std_m"] - h["jitter_std_m"]) / max(b["jitter_std_m"], 1e-6)) * 100.0
        improvements = {
            "mae_reduction_pct": round(mae_red, 2),
            "rmse_reduction_pct": round(rmse_red, 2),
            "jitter_mad_reduction_pct": round(jit_mad_red, 2),
            "jitter_std_reduction_pct": round(jit_std_red, 2),
        }
        best_jitter_red = max(jit_mad_red, jit_std_red)
        thresholds_passed = (
            mae_red >= TARGET_THRESHOLDS["min_mae_reduction_pct"]
            and rmse_red >= TARGET_THRESHOLDS["min_rmse_reduction_pct"]
            and best_jitter_red >= TARGET_THRESHOLDS["min_jitter_reduction_pct"]
        )

    status = "baseline_only" if not HAS_DISTANCE_MODELS else ("pass" if thresholds_passed else "fail")
    return {
        "status": status,
        "has_distance_models": HAS_DISTANCE_MODELS,
        "targets": TARGET_THRESHOLDS,
        "models": models_summary,
        "scenarios": scenarios_summary,
        "improvements_vs_baseline": improvements,
        "thresholds_passed": thresholds_passed,
    }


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


def _is_cross_class_duplicate(lbl_a: str, box_a: Tuple[int, int, int, int], lbl_b: str, box_b: Tuple[int, int, int, int]) -> bool:
    iou = _iou_xyxy(box_a, box_b)
    if iou <= 0.0:
        return False
    same_group = (
        (lbl_a == lbl_b)
        or (lbl_a in SIGN_SYNONYMS and lbl_b in SIGN_SYNONYMS)
        or (lbl_a in HEAVY_VEHICLE_GROUP and lbl_b in HEAVY_VEHICLE_GROUP)
        or (lbl_a in TWO_WHEELER_GROUP and lbl_b in TWO_WHEELER_GROUP)
    )
    if same_group and iou > 0.45:
        return True
    if (lbl_a == "road_obstacle" or lbl_b == "road_obstacle") and iou > 0.38:
        return True
    return False


def _discover_benchmark_videos() -> List[Tuple[str, str]]:
    """Locate representative Tam Dao real videos (clear landscape, portrait turn, dense fog)."""
    candidates = [
        ("clear_landscape_1795749985973", [
            os.path.join(ROOT_DIR, "1795749985973_280893360134707748_6805271962643469232.mp4"),
        ]),
        ("portrait_turn_1795856273230", [
            os.path.join(ROOT_DIR, "1795856273230_280893360134707748_6805271962643469232.mp4"),
            os.path.join(ROOT_DIR, "New folder", "1795856273230_280893360134707748_6805271962643469232.mp4"),
        ]),
        ("dense_fog_1795749986287", [
            os.path.join(ROOT_DIR, "1795749986287_280893360134707748_6805271962643469232.mp4"),
        ]),
    ]
    found: List[Tuple[str, str]] = []
    for tag, paths in candidates:
        for p in paths:
            if os.path.exists(p):
                found.append((tag, p))
                break
    return found


def run_real_video_diagnostics(quick: bool = False) -> Dict[str, Any]:
    """Measure non-GT diagnostics on real Tam Dao videos (never fabricating pseudo-GT MAE)."""
    videos = _discover_benchmark_videos()
    if not videos:
        return {"videos": [], "summary": {"videos_evaluated": 0, "note": "No Tam Dao videos found"}}

    analyzer = SafetyAnalyzer()
    depth_pt = os.path.join(ROOT_DIR, "models", "pretrained", "yolo26n-depth.pt")
    yolo_depth = None
    if os.path.exists(depth_pt):
        from ultralytics import YOLO

        yolo_depth = YOLO(depth_pt)

    frames_per_video = 10 if quick else 20
    video_results: List[Dict[str, Any]] = []

    all_delta_d: List[float] = []
    all_near_abs_diff: List[float] = []
    all_near_within_25: List[bool] = []
    total_dets_all = 0
    total_dups_all = 0
    total_ms_all = 0.0
    total_frames_all = 0

    for tag, vpath in videos:
        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            continue
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps_vid = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        start_idx = min(max(0, total_frames // 4), max(0, total_frames - frames_per_video * 2))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

        analyzer.reset_temporal_state()
        prev_dets: List[Tuple[str, float, float, float]] = []  # (label, cx_norm, cy_norm, dist_m)
        vid_delta_d: List[float] = []
        vid_near_diffs: List[float] = []
        vid_near_ok: List[bool] = []
        vid_dups = 0
        vid_dets = 0
        vid_ms = 0.0
        sampled = 0

        for step in range(frames_per_video):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_idx = start_idx + step * 2
            t0 = time.perf_counter()
            analysis, _ = analyzer.analyze_frame(frame, frame_idx, fps_vid)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            vid_ms += elapsed_ms
            sampled += 1

            # Check cross-class duplicate rate on emitted detections
            dets = analysis.detections
            vid_dets += len(dets)
            for i in range(len(dets)):
                for j in range(i + 1, len(dets)):
                    if _is_cross_class_duplicate(dets[i].label, dets[i].bbox, dets[j].label, dets[j].bbox):
                        vid_dups += 1

            # Temporal frame-to-frame delta_d on matched hazards
            curr_dets: List[Tuple[str, float, float, float]] = []
            for d in dets:
                cx_n = 0.5 * (d.bbox[0] + d.bbox[2]) / max(frame.shape[1], 1)
                cy_n = 0.5 * (d.bbox[1] + d.bbox[3]) / max(frame.shape[0], 1)
                curr_dets.append((d.label, cx_n, cy_n, float(d.distance_m)))
                best_dist = None
                best_c = 0.10
                for pl, pcx, pcy, pd in prev_dets:
                    same_g = (
                        pl == d.label
                        or (pl in HEAVY_VEHICLE_GROUP and d.label in HEAVY_VEHICLE_GROUP)
                        or (pl in TWO_WHEELER_GROUP and d.label in TWO_WHEELER_GROUP)
                    )
                    if not same_g:
                        continue
                    cd = math.hypot(cx_n - pcx, cy_n - pcy)
                    if cd <= best_c:
                        best_c = cd
                        best_dist = pd
                if best_dist is not None and d.distance_m > 0 and best_dist > 0:
                    vid_delta_d.append(abs(float(d.distance_m) - best_dist))
            prev_dets = curr_dets

            # Independent near-range (<=16m) agreement check against native 768px yolo26n-depth.pt
            if yolo_depth is not None and dets:
                d_res = yolo_depth.predict(frame, imgsz=768, verbose=False)[0]
                if getattr(d_res, "depth", None) is not None:
                    dmap = d_res.depth.data.cpu().numpy()
                    if dmap.ndim == 3:
                        dmap = dmap[0]
                    dh, dw = dmap.shape[:2]
                    for d in dets:
                        x1, y1, x2, y2 = d.bbox
                        bw = max(1, x2 - x1)
                        bh = max(1, y2 - y1)
                        ix1 = max(0, int((x1 + 0.2 * bw) * dw / max(frame.shape[1], 1)))
                        iy1 = max(0, int((y1 + 0.2 * bh) * dh / max(frame.shape[0], 1)))
                        ix2 = min(dw, int((x2 - 0.2 * bw) * dw / max(frame.shape[1], 1)))
                        iy2 = min(dh, int((y2 - 0.2 * bh) * dh / max(frame.shape[0], 1)))
                        if ix2 > ix1 and iy2 > iy1:
                            core_d = float(np.percentile(dmap[iy1:iy2, ix1:ix2], 35))
                            if 1.5 <= core_d <= 16.0 and d.distance_m > 0:
                                diff = abs(float(d.distance_m) - core_d)
                                vid_near_diffs.append(diff)
                                vid_near_ok.append(diff <= 0.25 * core_d)

            # Skip 1 frame to keep consecutive stride=2 realistic
            cap.read()

        cap.release()

        dup_rate = (vid_dups / max(vid_dets, 1)) * 100.0
        avg_ms = vid_ms / max(sampled, 1)
        fps = 1000.0 / max(avg_ms, 1e-3)
        mad_dd = float(np.median(vid_delta_d)) if vid_delta_d else 0.0
        near_mae = float(np.mean(vid_near_diffs)) if vid_near_diffs else None
        near_w25 = float(np.mean(vid_near_ok) * 100.0) if vid_near_ok else None

        video_results.append(
            {
                "tag": tag,
                "resolution": f"{fw}x{fh}",
                "frames_sampled": sampled,
                "detections": vid_dets,
                "cross_class_duplicates": vid_dups,
                "duplicate_rate_pct": round(dup_rate, 2),
                "mad_delta_d_m": round(mad_dd, 3),
                "matched_pairs": len(vid_delta_d),
                "near_range_samples": len(vid_near_diffs),
                "near_range_yolo26_mae_m": round(near_mae, 3) if near_mae is not None else None,
                "near_range_within_25pct": round(near_w25, 2) if near_w25 is not None else None,
                "avg_latency_ms": round(avg_ms, 1),
                "fps": round(fps, 2),
            }
        )

        all_delta_d.extend(vid_delta_d)
        all_near_abs_diff.extend(vid_near_diffs)
        all_near_within_25.extend(vid_near_ok)
        total_dets_all += vid_dets
        total_dups_all += vid_dups
        total_ms_all += vid_ms
        total_frames_all += sampled

    avg_ms_all = total_ms_all / max(total_frames_all, 1)
    summary = {
        "videos_evaluated": len(video_results),
        "frames_sampled": total_frames_all,
        "total_detections": total_dets_all,
        "cross_class_duplicates": total_dups_all,
        "duplicate_rate_pct": round((total_dups_all / max(total_dets_all, 1)) * 100.0, 2),
        "mad_delta_d_m": round(float(np.median(all_delta_d)) if all_delta_d else 0.0, 3),
        "near_range_samples": len(all_near_abs_diff),
        "near_range_yolo26_mae_m": round(float(np.mean(all_near_abs_diff)), 3) if all_near_abs_diff else None,
        "near_range_within_25pct": round(float(np.mean(all_near_within_25) * 100.0), 2) if all_near_within_25 else None,
        "avg_latency_ms": round(avg_ms_all, 1),
        "fps": round(1000.0 / max(avg_ms_all, 1e-3), 2),
    }
    return {"videos": video_results, "summary": summary}


def _print_report(report: Dict[str, Any]) -> None:
    print("\n=== (a) SYNTHETIC CONTROLLED PERSPECTIVE SUITE (Known 3D Ground Truth d_true) ===")
    header = f"{'Model':<22} | {'Samples':>7} | {'MAE (m)':>8} | {'RMSE (m)':>8} | {'<=15%':>7} | {'Jitter MAD':>10} | {'Jitter STD':>10}"
    print(header)
    print("-" * len(header))
    for name, m in report["models"].items():
        print(
            f"{name:<22} | {m['samples']:>7d} | {m['mae_m']:>8.3f} | {m['rmse_m']:>8.3f} | "
            f"{m['pct_within_15']:>6.2f}% | {m['jitter_mad_m']:>10.3f} | {m['jitter_std_m']:>10.3f}"
        )

    print("\n--- Per-Scenario Breakdown (MAE / RMSE / <=15%) ---")
    for sc, mmap in report["scenarios"].items():
        parts = [f"{mn}: MAE={mm['mae_m']:.2f}m, <=15%={mm['pct_within_15']:.1f}%" for mn, mm in mmap.items()]
        print(f"  * {sc:<20}: " + " | ".join(parts))

    if report["improvements_vs_baseline"]:
        imp = report["improvements_vs_baseline"]
        print(
            f"\nImprovement (hybrid_kalman vs baseline_pinhole): "
            f"MAE -{imp['mae_reduction_pct']:.1f}%, RMSE -{imp['rmse_reduction_pct']:.1f}%, "
            f"Jitter MAD -{imp['jitter_mad_reduction_pct']:.1f}% / STD -{imp['jitter_std_reduction_pct']:.1f}% "
            f"=> Thresholds Passed: {report['thresholds_passed']}"
        )
    else:
        print(f"\n[Note] src/distance_models.py not yet present (status={report['status']}).")

    real = report.get("real_video_diagnostics")
    if real:
        print("\n=== (b) REAL-VIDEO DIAGNOSTIC SUITE (Tam Dao Non-GT Metrics) ===")
        rhead = f"{'Video':<30} | {'Res':<9} | {'Dets':>4} | {'Dups':>4} | {'MAD(dD)':>7} | {'<=16m MAE':>9} | {'ms/fr':>6} | {'FPS':>5}"
        print(rhead)
        print("-" * len(rhead))
        for vr in real.get("videos", []):
            nmae = f"{vr['near_range_yolo26_mae_m']:.2f}m" if vr["near_range_yolo26_mae_m"] is not None else "n/a"
            print(
                f"{vr['tag']:<30} | {vr['resolution']:<9} | {vr['detections']:>4d} | "
                f"{vr['cross_class_duplicates']:>4d} | {vr['mad_delta_d_m']:>7.3f} | {nmae:>9} | "
                f"{vr['avg_latency_ms']:>6.1f} | {vr['fps']:>5.2f}"
            )
        rs = real.get("summary", {})
        print(
            f"Summary: frames={rs.get('frames_sampled', 0)}, dets={rs.get('total_detections', 0)}, "
            f"dup_rate={rs.get('duplicate_rate_pct', 0.0):.2f}%, MAD(dD)={rs.get('mad_delta_d_m', 0.0):.3f}m, "
            f"avg_ms={rs.get('avg_latency_ms', 0.0):.1f}ms ({rs.get('fps', 0.0):.2f} FPS)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark distance diagnosis models (Synthetic + Real Videos)")
    parser.add_argument("--real-videos", action="store_true", help="Run real Tam Dao video non-GT diagnostics")
    parser.add_argument("--json-out", default="", help="Optional path to write JSON benchmark report")
    parser.add_argument("--quick", action="store_true", help="Run smaller fast sample counts")
    args = parser.parse_args()

    report = run_synthetic_benchmark(quick=args.quick)
    if args.real_videos:
        report["real_video_diagnostics"] = run_real_video_diagnostics(quick=args.quick)

    _print_report(report)

    if args.json_out:
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nSaved JSON benchmark report: {args.json_out}")

    if report["has_distance_models"] and not report["thresholds_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
