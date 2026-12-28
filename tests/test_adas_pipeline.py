"""Automated verification tests for Adventure AI Copilot (100m ADAS, Spectral, Sync Server)."""

import base64
from http.server import ThreadingHTTPServer
import json
import os
import sys
import tempfile
import threading
import unittest
from urllib.request import Request, urlopen

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from boost_session import run_static_audit
from distance_benchmark import run_synthetic_benchmark
from distance_models import DistanceDiagnosisEngine, KalmanDistanceFilter1D, estimate_aspect_focal_norm
from merge_public_datasets import apply_synthetic_fog, merge_public_yolo_dataset
from prepare_dataset import _import_external_samples
from safety_warning import (
    DetectionItem,
    FrameAnalysis,
    SafetyAnalyzer,
    apply_clahe_dehaze,
    build_corridor_polygons,
    compute_fog_score,
    estimate_distance_meters,
)
from smart_capture import SmartMemoryStore
from spectral_fusion import RadarTarget, SpectralFusionVisualizer, parse_radar_packet
from sync_server import SyncRepository, make_handler
from video_utils import is_ego_mount_box


class TestAdasAndSync(unittest.TestCase):
    def test_distance_estimation_100m_range(self) -> None:
        d_car_100 = estimate_distance_meters("car", 0.013)
        self.assertGreaterEqual(d_car_100, 90.0)
        self.assertLessEqual(d_car_100, 115.0)

        d_truck_100 = estimate_distance_meters("truck", 0.024)
        self.assertGreaterEqual(d_truck_100, 90.0)
        self.assertLessEqual(d_truck_100, 115.0)

        d_near = estimate_distance_meters("car", 0.30)
        self.assertLess(d_near, 6.0)

    def test_four_tier_corridors(self) -> None:
        h100, far_p, caut_p, dang_p = build_corridor_polygons(1280, 720)
        self.assertEqual(h100.shape, (4, 2))
        self.assertEqual(far_p.shape, (4, 2))
        self.assertEqual(caut_p.shape, (4, 2))
        self.assertEqual(dang_p.shape, (4, 2))

    def test_ego_mount_filter(self) -> None:
        self.assertTrue(is_ego_mount_box(60, 420, 1200, 710, 1280, 720, label="motorcycle"))
        self.assertFalse(is_ego_mount_box(550, 260, 620, 320, 1280, 720, label="car"))

    def test_fog_score_and_dehaze(self) -> None:
        foggy = np.full((360, 640, 3), 185, dtype=np.uint8)
        score = compute_fog_score(foggy)
        self.assertGreaterEqual(score, 0.45)
        dehazed = apply_clahe_dehaze(foggy)
        self.assertEqual(dehazed.shape, foggy.shape)

    def test_spectral_fusion_100m_rendering(self) -> None:
        targets = parse_radar_packet("RADAR:1:98.5:-6.2:1.5;2:12.0:-3.0:-4.0")
        self.assertEqual(len(targets), 2)
        self.assertAlmostEqual(targets[0].dist_m, 98.5, places=1)

        # Verify RADAR_V2 checksum parsing and rejection of tampered packets
        v2_payload = "1:6.50:-4.20:10.0"
        crc = 0
        for ch in v2_payload:
            crc = (crc ^ ord(ch)) & 0xFF
        v2_targets = parse_radar_packet(f"RADAR_V2:1000:2.10:{crc:02x}|{v2_payload}")
        self.assertEqual(len(v2_targets), 2)
        self.assertAlmostEqual(v2_targets[0].dist_m, 6.5, places=2)
        self.assertEqual(v2_targets[1].source, "HW_TOF")
        self.assertAlmostEqual(v2_targets[1].dist_m, 2.10, places=2)
        self.assertEqual(parse_radar_packet(f"RADAR_V2:1000:2.10:ff|{v2_payload}"), [])

        vis = SpectralFusionVisualizer()
        vis.depth_estimator.model = None  # Use fast geometric depth for unit test
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        analysis = FrameAnalysis(
            frame_idx=0,
            timestamp_sec=0.0,
            overall_risk="CAUTION",
            fog_score=0.1,
            is_foggy=False,
            pan_dx=0.0,
            inattention_alert=False,
            scenic_pan=False,
            detections=[
                DetectionItem(
                    label="car",
                    confidence=0.82,
                    bbox=(300, 140, 322, 152),
                    risk="CAUTION",
                    height_ratio=0.033,
                    in_corridor=True,
                    distance_m=95.0,
                )
            ],
            nearest_distance_m=95.0,
            far_100m_warning=True,
        )
        canvas, out_targets = vis.render_fusion_frame(frame, frame.copy(), analysis, hw_targets=targets)
        self.assertEqual(canvas.shape, (720, 1280, 3))
        self.assertEqual(len(out_targets), 2)

    def test_smart_capture_and_sync_server_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "outputs")
            store = SmartMemoryStore(output_dir=out_dir, reset_db=True)
            img = np.full((240, 320, 3), 60, dtype=np.uint8)
            analysis = FrameAnalysis(
                frame_idx=10,
                timestamp_sec=1.5,
                overall_risk="CAUTION",
                fog_score=0.2,
                is_foggy=False,
                pan_dx=0.1,
                inattention_alert=False,
                scenic_pan=False,
                detections=[
                    DetectionItem("car", 0.78, (150, 70, 165, 78), "CAUTION", 0.013, True, 99.0)
                ],
                nearest_distance_m=99.0,
                far_100m_warning=True,
            )
            rec = store.evaluate_and_capture("test.mp4", img, img, analysis)
            self.assertIsNotNone(rec)
            assert rec is not None
            self.assertIn("100m", rec.summary_vi)
            store.flush()
            self.assertTrue(os.path.exists(rec.image_path))

            # Start ephemeral Sync Server and test HTTP upload -> review -> export
            srv_dir = os.path.join(tmp, "server_data")
            repo = SyncRepository(srv_dir, tmp)
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(repo))
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                ok, jpg_buf = cv2.imencode(".jpg", img)
                self.assertTrue(ok)
                payload = {
                    "client_memory_id": 42,
                    "device_model": "Redmi Note 12 Pro 4G",
                    "app_version": "1.2.0-100m-sync",
                    "timestamp_ms": 1795800000000,
                    "source_label": "Camera máy",
                    "event_type": rec.event_type,
                    "risk_level": rec.risk_level,
                    "fog_score": rec.fog_score,
                    "objects_csv": rec.objects_csv,
                    "tags_csv": rec.tags_csv,
                    "summary_vi": rec.summary_vi,
                    "gps_label": "GPS: 21.4567, 105.6432",
                    "acceptance_status": "ACCEPTED",
                    "image_base64": base64.b64encode(jpg_buf.tobytes()).decode("ascii"),
                }
                req = Request(
                    f"http://127.0.0.1:{port}/api/memories",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req, timeout=5) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(body["ok"])
                    self.assertTrue(body["created"])
                    sid = body["server_id"]

                # Re-upload same client_memory_id + device_model should deduplicate
                with urlopen(req, timeout=5) as resp2:
                    body2 = json.loads(resp2.read().decode("utf-8"))
                    self.assertTrue(body2["ok"])
                    self.assertFalse(body2["created"])
                    self.assertEqual(body2["server_id"], sid)

                # Health check
                with urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as hresp:
                    hdata = json.loads(hresp.read().decode("utf-8"))
                    self.assertEqual(hdata["total"], 1)
                    self.assertEqual(hdata["accepted"], 1)

                # Export accepted samples for YOLO retraining
                ex_req = Request(f"http://127.0.0.1:{port}/api/export-dataset", data=b"{}", method="POST")
                with urlopen(ex_req, timeout=5) as ex_resp:
                    ex_data = json.loads(ex_resp.read().decode("utf-8"))
                    self.assertTrue(ex_data["ok"])
                    self.assertEqual(ex_data["exported_accepted"], 1)

                # Field-trip telemetry upload -> tag -> summary -> CSV export -> dashboard HTML
                ft_payload = {
                    "device_model": "Redmi Note 12 Pro 4G",
                    "app_version": "1.2.0",
                    "events": [
                        {
                            "client_event_id": 1,
                            "session_id": "trip_tam_dao",
                            "timestamp_ms": 1795800001000,
                            "latitude": 21.4567,
                            "longitude": 105.6432,
                            "speed_kmh": 42,
                            "risk_level": "CAUTION",
                            "nearest_meters": 22.0,
                            "ttc_seconds": 2.4,
                            "fog_score": 0.48,
                            "inference_ms": 34,
                            "objects_csv": "car",
                            "radar_source": "SIM_HIGHWAY_100M",
                            "user_label": "TP",
                        },
                        {
                            "client_event_id": 2,
                            "session_id": "trip_tam_dao",
                            "timestamp_ms": 1795800003000,
                            "latitude": 21.4570,
                            "longitude": 105.6438,
                            "speed_kmh": 45,
                            "risk_level": "DANGER",
                            "nearest_meters": 6.5,
                            "ttc_seconds": 1.1,
                            "fog_score": 0.52,
                            "inference_ms": 36,
                            "objects_csv": "motorcycle",
                            "radar_source": "SIM_FOG_HIDDEN_CAR",
                            "user_label": "AUTO",
                        },
                    ],
                }
                ft_req = Request(
                    f"http://127.0.0.1:{port}/api/field-trips/events",
                    data=json.dumps(ft_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(ft_req, timeout=5) as ft_resp:
                    ft_res = json.loads(ft_resp.read().decode("utf-8"))
                    self.assertTrue(ft_res["ok"])
                    self.assertEqual(ft_res["inserted"], 2)

                # Mark event #2 as FP
                lbl_req = Request(
                    f"http://127.0.0.1:{port}/api/field-trips/events/2/label",
                    data=json.dumps({"user_label": "FP"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(lbl_req, timeout=5) as lbl_resp:
                    self.assertTrue(json.loads(lbl_resp.read().decode("utf-8"))["ok"])

                with urlopen(f"http://127.0.0.1:{port}/api/field-trips", timeout=5) as ft_get:
                    ft_data = json.loads(ft_get.read().decode("utf-8"))
                    self.assertEqual(ft_data["summary"]["total_events"], 2)
                    self.assertEqual(ft_data["summary"]["tp_count"], 1)
                    self.assertEqual(ft_data["summary"]["fp_count"], 1)
                    self.assertAlmostEqual(ft_data["summary"]["precision_pct"], 50.0)

                with urlopen(f"http://127.0.0.1:{port}/api/field-trips/export-csv", timeout=5) as csv_resp:
                    csv_text = csv_resp.read().decode("utf-8-sig")
                    self.assertIn("trip_tam_dao", csv_text)
                    self.assertIn("SIM_FOG_HIDDEN_CAR", csv_text)

                with urlopen(f"http://127.0.0.1:{port}/", timeout=5) as html_resp:
                    dash_html = html_resp.read().decode("utf-8")
                    self.assertIn("routeCanvas", dash_html)
                    self.assertIn("trip_tam_dao", dash_html)
            finally:
                server.shutdown()
                server.server_close()

    def test_safety_analyzer_smoke_on_real_video_frame(self) -> None:
        sample_vid = os.path.join(ROOT_DIR, "1795749985973_280893360134707748_6805271962643469232.mp4")
        if not os.path.exists(sample_vid):
            self.skipTest("Sample video not found")
        cap = cv2.VideoCapture(sample_vid)
        ok, frame = cap.read()
        cap.release()
        self.assertTrue(ok)
        analyzer = SafetyAnalyzer()
        analysis, hud = analyzer.analyze_frame(frame, 0, 30.0)
        self.assertEqual(hud.shape, frame.shape)
        self.assertIn(analysis.overall_risk, ("SAFE", "CAUTION", "DANGER"))

    def test_mixed_distance_does_not_mislabel_100m(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SmartMemoryStore(output_dir=os.path.join(tmp, "outputs"), reset_db=True)
            img = np.full((240, 320, 3), 50, dtype=np.uint8)
            analysis = FrameAnalysis(
                frame_idx=5,
                timestamp_sec=0.5,
                overall_risk="CAUTION",
                fog_score=0.1,
                is_foggy=False,
                pan_dx=0.0,
                inattention_alert=False,
                scenic_pan=False,
                detections=[
                    DetectionItem("car", 0.90, (140, 120, 180, 160), "CAUTION", 0.08, True, 18.0),
                    DetectionItem("car", 0.72, (150, 70, 162, 78), "CAUTION", 0.013, True, 95.0),
                ],
                nearest_distance_m=18.0,
                far_100m_warning=False,
            )
            rec = store.evaluate_and_capture("mix.mp4", img, img, analysis)
            self.assertIsNotNone(rec)
            assert rec is not None
            self.assertNotIn("100m", rec.summary_vi)
            self.assertIn("[18m]", rec.summary_vi)

    def test_public_dataset_merge_81cls_and_fog_aug(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pub_dir = os.path.join(tmp, "roboflow_vn")
            target_dir = os.path.join(tmp, "adventure_adas")
            os.makedirs(os.path.join(pub_dir, "train", "images"), exist_ok=True)
            os.makedirs(os.path.join(pub_dir, "train", "labels"), exist_ok=True)
            with open(os.path.join(pub_dir, "data.yaml"), "w", encoding="utf-8") as yf:
                yf.write("names:\n  0: motorbike\n  1: pothole\n  2: car\n")

            img = np.full((240, 320, 3), 90, dtype=np.uint8)
            fog_img = apply_synthetic_fog(img, density=0.6)
            self.assertGreater(float(fog_img.mean()), float(img.mean()))

            cv2.imwrite(os.path.join(pub_dir, "train", "images", "sample1.jpg"), img)
            with open(os.path.join(pub_dir, "train", "labels", "sample1.txt"), "w", encoding="utf-8") as lf:
                lf.write("0 0.5 0.5 0.1 0.2\n1 0.3 0.7 0.08 0.08\n")

            stats = merge_public_yolo_dataset(
                src_dir=pub_dir,
                target_dataset_dir=target_dir,
                tag="vn",
                teacher_model_path="",
                fog_aug_ratio=1.0,
            )
            self.assertEqual(stats["imported_train"], 1)
            self.assertEqual(stats["fog_augmented"], 1)
            lbl_out = os.path.join(target_dir, "labels", "train", "vn_00000_sample1.txt")
            self.assertTrue(os.path.exists(lbl_out))
            with open(lbl_out, encoding="utf-8") as f:
                lines = [ln.strip() for ln in f.readlines() if ln.strip()]
            # motorbike -> 3 (motorcycle), pothole -> 80 (road_obstacle)
            self.assertTrue(lines[0].startswith("3 "))
            self.assertTrue(lines[1].startswith("80 "))

    def test_server_accepted_import_to_yolo_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ext_dir = os.path.join(tmp, "external_samples")
            srv_dir = os.path.join(ext_dir, "server_accepted")
            ds_dir = os.path.join(tmp, "dataset")
            os.makedirs(srv_dir, exist_ok=True)
            img = np.full((240, 320, 3), 80, dtype=np.uint8)
            img_name = "redmi_1_1795800000000_manual.jpg"
            cv2.imwrite(os.path.join(srv_dir, img_name), img)
            manifest = [
                {
                    "image_filename": img_name,
                    "detections_json": json.dumps([
                        {"label": "motorcycle", "x1": 0.2, "y1": 0.4, "x2": 0.4, "y2": 0.8},
                        {"label": "road_obstacle", "x1": 0.5, "y1": 0.6, "x2": 0.6, "y2": 0.7},
                    ]),
                }
            ]
            with open(os.path.join(srv_dir, "accepted_manifest.json"), "w", encoding="utf-8") as mf:
                json.dump(manifest, mf)

            stats = _import_external_samples(
                ext_dir,
                ds_dir,
                names_map={0: "person", 2: "car", 3: "motorcycle", 80: "road_obstacle"},
            )
            self.assertEqual(stats["external_server_accepted"], 1)
            lbl_path = os.path.join(ds_dir, "labels", "train", "ext_srv_0000_redmi_1_1795800000000_ma.txt")
            self.assertTrue(os.path.exists(lbl_path))
            with open(lbl_path, encoding="utf-8") as lf:
                lines = [ln.strip() for ln in lf.readlines() if ln.strip()]
            self.assertEqual(len(lines), 2)
            self.assertTrue(lines[0].startswith("3 "))
            self.assertTrue(lines[1].startswith("80 "))

    def test_distance_diagnosis_engine_cues_and_calibration(self) -> None:
        # 1. Rotation-invariant isotropic focal norm (1280x720 vs 720x1280)
        fy_land = estimate_aspect_focal_norm(1280, 720)
        fy_port = estimate_aspect_focal_norm(720, 1280)
        self.assertAlmostEqual(fy_land, 0.85 * ((1280 / 720) ** 0.5), places=3)
        self.assertAlmostEqual(fy_port, 0.85 * ((720 / 1280) ** 0.5), places=3)
        self.assertAlmostEqual(fy_land * 720.0, fy_port * 1280.0, delta=1.0)
        self.assertLess(fy_port, fy_land)

        eng = DistanceDiagnosisEngine()
        # Same normalized height (0.08) in portrait should yield closer distance than raw 0.85 pinhole
        est_port = eng.estimate_box_distance("car", (280, 560, 440, 662), 720, 1280, conf=0.85)
        self.assertLess(est_port.geo_distance_m, est_port.raw_pinhole_m)

        # 2. Occlusion width fallback vs side-profile guard
        # Bottom-clipped car (d_true ~ 10.7m at isotropic 816px focal, lower height clipped by ego hood, width intact)
        est_occ = eng.estimate_box_distance("car", (572, 650, 708, 715), 1280, 720, conf=0.85)
        self.assertGreater(est_occ.raw_pinhole_m, 13.0)
        self.assertLess(est_occ.geo_distance_m, 12.2)
        self.assertLess(est_occ.geo_distance_m, est_occ.raw_pinhole_m - 2.5)

        # Side-profile car (unclipped wide box obs_wh > 2.2 * expected_wh) must keep height cue (~21m) instead of collapsing to width
        est_side = eng.estimate_box_distance("car", (350, 280, 950, 340), 1280, 720, conf=0.85)
        self.assertGreaterEqual(est_side.geo_distance_m, 8.0)

        # 3. Ground-plane projection present for car, excluded for elevated signs
        est_car = eng.estimate_box_distance("car", (580, 320, 700, 403), 1280, 720, conf=0.85)
        est_sign = eng.estimate_box_distance("stop sign", (600, 360, 640, 403), 1280, 720, conf=0.85)
        self.assertIsNotNone(est_car.ground_distance_m)
        self.assertIsNone(est_sign.ground_distance_m)

        # 4. yolo26_depth central-60% 35th-percentile + saturation >= 24m
        bbox = (560, 320, 720, 440)  # 1280x720 -> 160x160 map coords: x=70..90, y=71..98
        dmap_near = np.full((160, 160), 22.0, dtype=np.float32)
        dmap_near[76:93, 74:86] = 8.5  # Central 60% = 8.5m, outer bbox margin = 22.0m bleed
        est_near = eng.estimate_box_distance(
            "car", bbox, 1280, 720, conf=0.85, depth_map=dmap_near, depth_kind="yolo26_depth"
        )
        self.assertEqual(est_near.source, "HYBRID_DEPTH")
        self.assertIsNotNone(est_near.neural_distance_m)
        assert est_near.neural_distance_m is not None
        self.assertAlmostEqual(est_near.neural_distance_m, 8.5, delta=0.6)

        dmap_sat = np.full((160, 160), 25.0, dtype=np.float32)
        est_sat = eng.estimate_box_distance(
            "car", bbox, 1280, 720, conf=0.85, depth_map=dmap_sat, depth_kind="yolo26_depth"
        )
        self.assertEqual(est_sat.source, "GEO_CAL")
        self.assertEqual(est_sat.distance_m, est_sat.geo_distance_m)

        # 5. midas_inv online scale-shift calibration
        eng_m = DistanceDiagnosisEngine()
        ys = np.linspace(0.0, 1.0, 160, dtype=np.float32)[:, None]
        dy = np.maximum(ys - 0.36, 0.015)
        road_d = np.clip((1.25 * fy_land) / dy, 1.5, 110.0)
        road_d[ys[:, 0] <= 0.37, :] = 60.0
        a_true, b_true = 0.25, 0.005
        midas_raw = np.repeat(np.clip(((1.0 / road_d) - b_true) / a_true, 0.0, 1.0), 160, axis=1).astype(np.float32)
        # Car at d_true = 10.0m -> y_bot = 0.36 + 1.25*fy_land/10 = 0.502 (361px), h = 1.55*fy_land/10 = 0.1757 (126px)
        car_box = (568, 235, 713, 361)
        midas_raw[52:80, 71:89] = float(np.clip(((1.0 / 10.0) - b_true) / a_true, 0.0, 1.0))
        est_m = eng_m.estimate_box_distance(
            "car", car_box, 1280, 720, conf=0.88, depth_map=midas_raw, depth_kind="midas_inv"
        )
        self.assertIsNotNone(est_m.neural_distance_m)
        assert est_m.neural_distance_m is not None
        self.assertAlmostEqual(est_m.neural_distance_m, 10.0, delta=2.0)
        cal_map = eng_m.calibrate_midas_depth_map(midas_raw, 1280, 720, detection_anchors=[(car_box, 10.0)])
        self.assertIsNotNone(cal_map)
        assert cal_map is not None
        self.assertAlmostEqual(float(np.median(cal_map[58:70, 76:84])), 10.0, delta=2.0)

    def test_kalman_distance_filter_smoothing_and_spike_gating(self) -> None:
        kf = KalmanDistanceFilter1D(initial_dist_m=30.0, initial_vel_mps=0.0)
        trues = [30.0 - 1.2 * i for i in range(1, 13)]
        raw_errs = []
        kf_errs = []
        v_rel = 0.0
        d_est = 30.0
        for i, d_true in enumerate(trues):
            noise = 1.8 if (i % 2 == 0) else -1.8
            obs = d_true + noise
            d_est, v_rel, _ = kf.predict_and_update(obs, dt_sec=0.1, obs_sigma_m=1.6)
            raw_errs.append(abs(obs - d_true))
            kf_errs.append(abs(d_est - d_true))

        self.assertLess(float(np.mean(kf_errs)), float(np.mean(raw_errs)))
        self.assertLess(v_rel, -2.0)

        # Single-frame spike above innovation gate must be damped, not followed blindly
        d_before = d_est
        d_spiked, _, _ = kf.predict_and_update(d_before + 30.0, dt_sec=0.1, obs_sigma_m=1.5)
        self.assertLess(abs(d_spiked - d_before), 8.0)

    def test_safety_analyzer_cross_class_nms_and_depth_reuse(self) -> None:
        class _FakeTensor:
            def __init__(self, vals):
                self._vals = vals

            def item(self):
                return self._vals[0]

            def tolist(self):
                return list(self._vals)

        class _FakeBox:
            def __init__(self, cls_id: int, conf: float, xyxy):
                self.cls = [_FakeTensor([cls_id])]
                self.conf = [_FakeTensor([conf])]
                self.xyxy = [_FakeTensor(xyxy)]

        class _FakeResult:
            def __init__(self, boxes):
                self.boxes = boxes

        class _StubModel:
            names = {2: "car", 7: "truck"}

            def predict(self, _img, **_kwargs):
                return [
                    _FakeResult(
                        [
                            _FakeBox(2, 0.86, [500, 360, 680, 500]),  # car
                            _FakeBox(7, 0.61, [505, 365, 675, 498]),  # overlapping truck duplicate
                            _FakeBox(2, 0.45, [625, 185, 650, 195]),  # distant car inside horizon_100m
                        ]
                    )
                ]

        analyzer = SafetyAnalyzer(enable_horizon_zoom=False, enable_depth=False)
        analyzer.model = _StubModel()
        analyzer._class_filter = None

        frame = np.full((720, 1280, 3), 65, dtype=np.uint8)
        pre_dmap = np.full((160, 160), 11.0, dtype=np.float32)
        analysis, _ = analyzer.analyze_frame(frame, frame_idx=0, fps=30.0, depth_map=pre_dmap)

        # car + truck collapsed to 1 detection, while frame-0 horizon_100m car is preserved
        self.assertEqual(len(analysis.detections), 2)
        labels = [d.label for d in analysis.detections]
        self.assertEqual(labels.count("car"), 2)
        self.assertNotIn("truck", labels)
        self.assertIs(analyzer.last_depth_map, pre_dmap)
        self.assertIs(analysis.depth_map, pre_dmap)

    def test_spectral_fusion_depth_orientation_spatial_matching_and_reuse(self) -> None:
        vis = SpectralFusionVisualizer()
        frame = np.zeros((360, 640, 3), dtype=np.uint8)

        # 1. infer_inverse_depth orientation: near (4m) > far (32m) for yolo26_depth & geometric fallback
        metric_map = np.full((360, 640), 32.0, dtype=np.float32)
        metric_map[220:, :] = 4.0
        inv_metric = vis.depth_estimator.infer_inverse_depth(frame, precomputed_depth_map=metric_map)
        self.assertGreater(float(inv_metric[300, 320]), float(inv_metric[40, 320]))

        vis.depth_estimator.model = None
        vis.depth_estimator.active_backend = "geometric"
        inv_geo = vis.depth_estimator.infer_inverse_depth(frame)
        self.assertGreater(float(inv_geo[300, 320]), float(inv_geo[40, 320]))

        # 2. Spatial (angle_deg, dist_m) matching beats wrong index order
        det_left = DetectionItem("person", 0.85, (80, 220, 140, 440), "DANGER", 0.30, True, 6.0)
        det_right = DetectionItem("truck", 0.88, (1040, 200, 1180, 400), "CAUTION", 0.28, True, 22.0)
        dets = [det_left, det_right]
        # Reversed target order relative to dets
        tgt_right = RadarTarget(target_id=1, dist_m=22.0, speed_mps=-2.0, angle_deg=24.5)
        tgt_left = RadarTarget(target_id=2, dist_m=6.0, speed_mps=-1.0, angle_deg=-26.5)

        matched_r = vis._match_detection_for_target(tgt_right, dets, frame_w=1280)
        matched_l = vis._match_detection_for_target(tgt_left, dets, frame_w=1280)
        self.assertIsNotNone(matched_r)
        self.assertIsNotNone(matched_l)
        assert matched_r is not None and matched_l is not None
        self.assertEqual(matched_r.label, "truck")
        self.assertEqual(matched_l.label, "person")

        # 3. precomputed_depth_map reuse does not invoke underlying model.predict
        class _FailIfCalledModel:
            def predict(self, *_args, **_kwargs):
                raise AssertionError("depth model.predict must not be called when precomputed_depth_map is passed")

        vis.depth_estimator.model = _FailIfCalledModel()
        vis.depth_estimator.active_backend = "yolo26_depth"
        analysis = FrameAnalysis(
            frame_idx=1,
            timestamp_sec=0.1,
            overall_risk="DANGER",
            fog_score=0.1,
            is_foggy=False,
            pan_dx=0.0,
            inattention_alert=False,
            scenic_pan=False,
            detections=dets,
            nearest_distance_m=6.0,
        )
        canvas, out_targets = vis.render_fusion_frame(
            frame,
            frame.copy(),
            analysis,
            hw_targets=[tgt_right, tgt_left],
            precomputed_depth_map=metric_map,
        )
        self.assertEqual(canvas.shape, (720, 1280, 3))
        self.assertEqual(len(out_targets), 2)

    def test_distance_benchmark_synthetic_thresholds(self) -> None:
        report = run_synthetic_benchmark(quick=True)
        self.assertEqual(report["status"], "pass")
        self.assertTrue(report["thresholds_passed"])
        imp = report["improvements_vs_baseline"]
        self.assertGreaterEqual(imp["mae_reduction_pct"], 40.0)
        self.assertGreaterEqual(imp["rmse_reduction_pct"], 40.0)
        self.assertGreaterEqual(max(imp["jitter_mad_reduction_pct"], imp["jitter_std_reduction_pct"]), 35.0)

    def test_boost_static_audit_clean(self) -> None:
        audit = run_static_audit(mode="quick")
        self.assertEqual(audit["status"], "pass")
        high_or_crit = [f for f in audit["findings"] if f["severity"] in ("CRITICAL", "HIGH")]
        self.assertEqual(high_or_crit, [])

    def test_depth_map_shape_normalization_regression(self) -> None:
        eng = DistanceDiagnosisEngine()
        bbox = (560, 320, 720, 440)  # raw pinhole ~ 9.2m

        # Malformed / degenerate shapes (1D and 1x1) must fall back cleanly to geometry
        for bad_map in (
            np.full((256,), 8.5, dtype=np.float32),
            np.full((1, 1), 8.5, dtype=np.float32),
        ):
            est_bad = eng.estimate_box_distance(
                "car", bbox, 1280, 720, conf=0.85, depth_map=bad_map, depth_kind="yolo26_depth"
            )
            self.assertIsNone(est_bad.neural_distance_m)
            self.assertEqual(est_bad.source, "GEO_CAL")

        # Valid 3D/4D layouts: (1, 1, 64, 64), (64, 64, 1), (1, 64, 64)
        for good_map in (
            np.full((1, 1, 64, 64), 8.5, dtype=np.float32),
            np.full((64, 64, 1), 8.5, dtype=np.float32),
            np.full((1, 64, 64), 8.5, dtype=np.float32),
        ):
            est_good = eng.estimate_box_distance(
                "car", bbox, 1280, 720, conf=0.85, depth_map=good_map, depth_kind="yolo26_depth"
            )
            self.assertIsNotNone(est_good.neural_distance_m)
            assert est_good.neural_distance_m is not None
            self.assertAlmostEqual(est_good.neural_distance_m, 8.5, delta=0.2)
            self.assertEqual(est_good.source, "HYBRID_DEPTH")

    def test_offscreen_and_degenerate_bbox_depth_guard(self) -> None:
        eng = DistanceDiagnosisEngine()
        dmap = np.full((64, 64), 9.0, dtype=np.float32)
        dmap[0, 0] = 3.0  # Sentinel at origin that invalid boxes must never sample

        for bad_box in (
            (-500, -500, -100, -100),  # completely off-screen negative
            (300, 300, 100, 100),      # inverted coordinates
            (100, 100, 100, 100),      # zero-area box
        ):
            est = eng.estimate_box_distance(
                "car", bad_box, 1280, 720, conf=0.85, depth_map=dmap, depth_kind="yolo26_depth"
            )
            self.assertIsNone(est.neural_distance_m)

    def test_yolo26_depth_pytorch_vs_onnx_scale_fill_parity(self) -> None:
        pt_path = os.path.join(ROOT_DIR, "models", "pretrained", "yolo26n-depth.pt")
        onnx_path = os.path.join(ROOT_DIR, "android-app", "app", "src", "main", "assets", "yolo26n_depth.onnx")
        if not (os.path.exists(pt_path) and os.path.exists(onnx_path)):
            self.skipTest("yolo26n-depth PyTorch or Android ONNX asset missing")
        try:
            import onnxruntime as ort
            from ultralytics import YOLO
        except ImportError:
            self.skipTest("onnxruntime or ultralytics unavailable")

        sample_vid = os.path.join(ROOT_DIR, "1795749985973_280893360134707748_6805271962643469232.mp4")
        frame = None
        if os.path.exists(sample_vid):
            cap = cv2.VideoCapture(sample_vid)
            ok, frame = cap.read()
            cap.release()
            if not ok:
                frame = None
        if frame is None:
            # Deterministic synthetic road gradient frame
            y_grad = np.linspace(40, 200, 720, dtype=np.uint8)[:, None]
            frame = np.repeat(y_grad, 1280, axis=1)
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        in_shape = sess.get_inputs()[0].shape
        d_h = int(in_shape[2]) if isinstance(in_shape[2], int) else 384
        d_w = int(in_shape[3]) if isinstance(in_shape[3], int) else 384

        pt_model = YOLO(pt_path)
        pt_res = pt_model.predict(frame, imgsz=max(d_h, d_w), verbose=False)[0]
        pt_depth = np.squeeze(pt_res.depth.data.cpu().numpy()).astype(np.float32)
        pt_resized = cv2.resize(pt_depth, (d_w, d_h), interpolation=cv2.INTER_LINEAR)

        # Android scale_fill=True preprocessing: direct stretch-resize d_w x d_h, RGB, [0..1], NCHW
        resized = cv2.resize(frame, (d_w, d_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(rgb, (2, 0, 1))[None, ...].copy()

        out_onnx = sess.run(None, {sess.get_inputs()[0].name: inp})[0]
        self.assertEqual(out_onnx.shape, (1, 1, d_h, d_w))
        onnx_2d = out_onnx[0, 0].astype(np.float32)

        mae = float(np.mean(np.abs(pt_resized - onnx_2d)))
        corr = float(np.corrcoef(pt_resized.ravel(), onnx_2d.ravel())[0, 1])
        self.assertLess(mae, 0.15)
        self.assertGreater(corr, 0.99)

    def test_depth_ema_scale_horizon_fog_ego_helmet_and_tof(self) -> None:
        # 1. Online EMA scale calibration corrects 1.6x overestimated low-res depth + occlusion override
        eng = DistanceDiagnosisEngine()
        # Unclipped anchor car at ~9m in 720x1280 where raw depth reports 14.5m (~0.62x scale)
        car_box = (275, 510, 445, 650)
        geo_car = eng.estimate_box_distance("car", car_box, 720, 1280, conf=0.88).geo_distance_m
        dmap = np.full((160, 160), geo_car * 1.60, dtype=np.float32)
        scale = eng.calibrate_yolo_depth_frame([("car", 0.88, car_box)], dmap, 720, 1280)
        self.assertLess(scale, 0.80)

        # Partially occluded worker (small height, raw depth 13.0m -> calibrated ~8.1m vs pinhole ~20m)
        worker_box = (300, 520, 355, 595)
        dmap_occ = np.full((160, 160), 13.0, dtype=np.float32)
        est_occ = eng.estimate_box_distance(
            "person", worker_box, 720, 1280, conf=0.72, depth_map=dmap_occ, depth_kind="yolo26_depth"
        )
        self.assertIsNotNone(est_occ.neural_distance_m)
        self.assertLess(est_occ.distance_m, 14.0)

        # 2. Horizon-band fog score catches fog above wet dark foreground asphalt
        mixed_road = np.full((360, 640, 3), 35, dtype=np.uint8)
        for y in range(200, 360, 6):
            cv2.line(mixed_road, (0, y), (640, y), (220, 220, 220), 2)
        mixed_road[int(0.15 * 360):int(0.55 * 360), :] = 185  # Uniform bright fog in horizon band
        self.assertGreaterEqual(compute_fog_score(mixed_road), 0.45)

        # 3. Ego-mount bottom-center helmet & corner suppression
        self.assertTrue(is_ego_mount_box(446, 600, 1020, 709, 1280, 720, label="person"))
        self.assertTrue(is_ego_mount_box(0, 675, 434, 1279, 720, 1280, label="car"))

        # 4. RADAR_V2 ToF extraction (both with LD2450 targets and ToF-only empty payload)
        v2_payload = "1:6.50:-4.20:18.0"
        crc = 0
        for ch in v2_payload:
            crc = (crc ^ ord(ch)) & 0xFF
        t_with_tof = parse_radar_packet(f"RADAR_V2:1000:1.85:{crc:02x}|{v2_payload}")
        self.assertEqual(len(t_with_tof), 2)
        self.assertTrue(any(t.source == "HW_TOF" and abs(t.dist_m - 1.85) < 0.05 for t in t_with_tof))

        tof_only = parse_radar_packet("RADAR_V2:1000:1.40:00|")
        self.assertEqual(len(tof_only), 1)
        self.assertEqual(tof_only[0].source, "HW_TOF")
        self.assertAlmostEqual(tof_only[0].dist_m, 1.40, places=2)

    def test_sync_server_ota_models_manifest_and_download(self) -> None:
        import hashlib
        import json
        import tempfile
        import threading
        import urllib.error
        import urllib.request
        from http.server import ThreadingHTTPServer
        from sync_server import SyncRepository, make_handler

        with tempfile.TemporaryDirectory() as tmp:
            fake_root = os.path.join(tmp, "repo")
            models_dir = os.path.join(fake_root, "models")
            os.makedirs(models_dir, exist_ok=True)
            yolo_bytes = b"ONNX_DUMMY_YOLO_V13_" * 128
            depth_bytes = b"ONNX_DUMMY_DEPTH_384_" * 96
            yolo_path = os.path.join(models_dir, "adventure_yolov8n.onnx")
            depth_path = os.path.join(models_dir, "yolo26n_depth.onnx")
            with open(yolo_path, "wb") as f:
                f.write(yolo_bytes)
            with open(depth_path, "wb") as f:
                f.write(depth_bytes)

            repo = SyncRepository(os.path.join(tmp, "server_data"), fake_root)
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(repo))
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/models", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    data = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(data["ok"])
                by_name = {m["name"]: m for m in data["models"]}
                self.assertIn("yolov8n.onnx", by_name)
                self.assertIn("yolo26n_depth.onnx", by_name)
                self.assertEqual(by_name["yolov8n.onnx"]["size_bytes"], len(yolo_bytes))
                self.assertEqual(
                    by_name["yolov8n.onnx"]["sha256"],
                    hashlib.sha256(yolo_bytes).hexdigest(),
                )

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/models/yolov8n.onnx", timeout=5) as mresp:
                    self.assertEqual(mresp.status, 200)
                    dl = mresp.read()
                self.assertEqual(dl, yolo_bytes)

                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/models/../secrets.txt", timeout=5)
                self.assertEqual(ctx.exception.code, 404)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
