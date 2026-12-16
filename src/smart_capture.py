"""AI Second Brain — Smart Capture & Recall indexing module."""

from contextlib import closing
from dataclasses import asdict, dataclass
import json
import os
import sqlite3
from typing import Dict, List, Optional
import cv2
import numpy as np

from safety_warning import FrameAnalysis


@dataclass
class MemoryRecord:
    video_name: str
    timestamp_sec: float
    event_type: str
    risk_level: str
    fog_score: float
    objects_csv: str
    tags_csv: str
    summary_vi: str
    image_path: str


class SmartMemoryStore:
    """Persists captured driving/adventure memories in SQLite and JSON."""

    def __init__(self, output_dir: str, reset_db: bool = False) -> None:
        self.output_dir = output_dir
        self.captures_dir = os.path.join(output_dir, "captures")
        os.makedirs(self.captures_dir, exist_ok=True)
        self.db_path = os.path.join(output_dir, "memory.db")
        self.json_path = os.path.join(output_dir, "memory_index.json")
        self._last_capture_ts: Dict[str, float] = {}
        self._records: List[MemoryRecord] = []
        self._init_db(reset_db)

    def _init_db(self, reset_db: bool) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            if reset_db:
                conn.execute("DROP TABLE IF EXISTS memories")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_name TEXT NOT NULL,
                    timestamp_sec REAL NOT NULL,
                    event_type TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    fog_score REAL NOT NULL,
                    objects_csv TEXT NOT NULL,
                    tags_csv TEXT NOT NULL,
                    summary_vi TEXT NOT NULL,
                    image_path TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def reset_cooldowns(self) -> None:
        self._last_capture_ts.clear()

    def _can_capture(self, key: str, ts: float, cooldown_sec: float) -> bool:
        prev = self._last_capture_ts.get(key)
        if prev is None or (ts - prev) >= cooldown_sec:
            self._last_capture_ts[key] = ts
            return True
        return False

    def evaluate_and_capture(
        self,
        video_name: str,
        raw_frame: np.ndarray,
        hud_frame: np.ndarray,
        analysis: FrameAnalysis,
    ) -> Optional[MemoryRecord]:
        """Decide whether the current frame is worth capturing as an AI Second Brain memory."""
        ts = analysis.timestamp_sec
        labels = sorted({d.label for d in analysis.detections})
        objects_csv = ", ".join(labels) if labels else "none"

        event_type: Optional[str] = None
        tags: List[str] = []
        summary_vi = ""

        dist_note = f" [{analysis.nearest_distance_m:.0f}m]" if analysis.nearest_distance_m is not None else ""
        if analysis.overall_risk == "DANGER" and self._can_capture("blackbox_incident", ts, 2.5):
            event_type = "blackbox_incident"
            tags = ["nguy hiểm", "hộp đen", "va chạm", *labels]
            summary_vi = f"Tình huống nguy hiểm cự ly gần{dist_note} ({objects_csv}) tại {ts:.1f}s"
        elif analysis.inattention_alert and self._can_capture("inattention_alert", ts, 3.0):
            event_type = "inattention_alert"
            tags = ["mất tập trung", "quay đầu", "đèo dốc"]
            summary_vi = f"Phát hiện quay đầu / lệch hướng nhìn kéo dài tại {ts:.1f}s"
        elif analysis.is_foggy and ("person" in labels or "car" in labels) and self._can_capture("fog_hazard", ts, 3.0):
            event_type = "fog_hazard"
            tags = ["sương mù", "tầm nhìn thấp", "tam đảo", *labels]
            summary_vi = f"Sương mù dày (mức {analysis.fog_score:.2f}) có {objects_csv}{dist_note} tại {ts:.1f}s"
        elif analysis.scenic_pan and analysis.overall_risk == "SAFE" and self._can_capture("scenic_moment", ts, 4.0):
            event_type = "scenic_moment"
            tags = ["phong cảnh", "ngắm cảnh", "auto-vlog", "thung lũng"]
            summary_vi = f"Khoảnh khắc quay ngắm phong cảnh (pan={analysis.pan_dx:+.2f}) tại {ts:.1f}s"
        elif any(lbl in ("stop sign", "traffic light", "traffic sign", "road sign") for lbl in labels) and self._can_capture("traffic_landmark", ts, 4.0):
            event_type = "traffic_landmark"
            tags = ["biển báo", "giao lộ", *labels]
            summary_vi = f"Ghi nhận điểm mốc giao thông ({objects_csv}) tại {ts:.1f}s"
        elif analysis.overall_risk == "CAUTION" and self._can_capture("caution_traffic", ts, 4.5):
            event_type = "caution_traffic"
            tags = ["chú ý", "giao thông", *labels]
            if analysis.far_100m_warning:
                tags.append("tầm xa 100m")
                summary_vi = f"Cảnh báo sớm 100m{dist_note} ({objects_csv}) tại {ts:.1f}s"
            else:
                summary_vi = f"Phương tiện/người phía trước trong vùng chú ý{dist_note} ({objects_csv}) tại {ts:.1f}s"

        if not event_type:
            return None

        if analysis.is_foggy and "sương mù" not in tags:
            tags.append("sương mù")

        stem = os.path.splitext(video_name)[0][:24]
        video_cap_dir = os.path.join(self.captures_dir, stem)
        os.makedirs(video_cap_dir, exist_ok=True)
        img_name = f"{event_type}_t{ts:05.2f}s.jpg".replace(":", "-")
        img_path = os.path.join(video_cap_dir, img_name)

        # Save raw frame for clean scenic/auto-vlog, or HUD frame for safety events
        frame_to_save = raw_frame if event_type == "scenic_moment" else hud_frame
        cv2.imwrite(img_path, frame_to_save)

        rec = MemoryRecord(
            video_name=video_name,
            timestamp_sec=ts,
            event_type=event_type,
            risk_level=analysis.overall_risk,
            fog_score=analysis.fog_score,
            objects_csv=objects_csv,
            tags_csv=", ".join(dict.fromkeys(tags)),
            summary_vi=summary_vi,
            image_path=img_path,
        )
        self._records.append(rec)
        return rec

    def flush(self) -> None:
        """Write all recorded memories to SQLite and JSON."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.executemany(
                """
                INSERT INTO memories (
                    video_name, timestamp_sec, event_type, risk_level,
                    fog_score, objects_csv, tags_csv, summary_vi, image_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r.video_name,
                        r.timestamp_sec,
                        r.event_type,
                        r.risk_level,
                        r.fog_score,
                        r.objects_csv,
                        r.tags_csv,
                        r.summary_vi,
                        r.image_path,
                    )
                    for r in self._records
                ],
            )
            conn.commit()

        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in self._records], f, ensure_ascii=False, indent=2)
