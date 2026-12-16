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
from spectral_fusion import SpectralFusionVisualizer, parse_radar_packet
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
