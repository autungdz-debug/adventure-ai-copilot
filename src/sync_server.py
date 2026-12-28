"""Lightweight LAN/Cloud Acceptance & Telemetry Sync Server for Adventure AI Copilot."""

import argparse
import base64
from contextlib import closing
import csv
from datetime import datetime
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import html
import io
import json
import os
import re
import shutil
import socket
import sqlite3
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse


class SyncRepository:
    """Thread-safe SQLite + image storage for synced driving memories."""

    ALLOWED_OTA_MODELS = ("yolov8n.onnx", "yolo26n_depth.onnx")

    def __init__(self, data_dir: str, root_dir: str) -> None:
        self.data_dir = os.path.abspath(data_dir)
        self.root_dir = os.path.abspath(root_dir)
        self.images_dir = os.path.join(self.data_dir, "images")
        os.makedirs(self.images_dir, exist_ok=True)
        self.db_path = os.path.join(self.data_dir, "server_memories.db")
        self._model_hash_cache: Dict[str, Tuple[int, int, str]] = {}
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        return closing(conn)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS synced_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    client_memory_id INTEGER NOT NULL,
                    device_model TEXT NOT NULL,
                    app_version TEXT NOT NULL,
                    timestamp_ms INTEGER NOT NULL,
                    source_label TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    fog_score REAL NOT NULL,
                    objects_csv TEXT NOT NULL,
                    tags_csv TEXT NOT NULL,
                    summary_vi TEXT NOT NULL,
                    gps_label TEXT NOT NULL,
                    acceptance_status TEXT NOT NULL DEFAULT 'PENDING',
                    detections_json TEXT NOT NULL DEFAULT '[]',
                    image_filename TEXT NOT NULL,
                    received_at TEXT NOT NULL,
                    UNIQUE(device_model, client_memory_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS field_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    device_model TEXT NOT NULL,
                    app_version TEXT NOT NULL,
                    client_event_id INTEGER NOT NULL,
                    session_id TEXT NOT NULL,
                    timestamp_ms INTEGER NOT NULL,
                    latitude REAL NOT NULL,
                    longitude REAL NOT NULL,
                    speed_kmh INTEGER NOT NULL,
                    risk_level TEXT NOT NULL,
                    nearest_meters REAL NOT NULL,
                    ttc_seconds REAL NOT NULL,
                    fog_score REAL NOT NULL,
                    inference_ms INTEGER NOT NULL,
                    objects_csv TEXT NOT NULL,
                    radar_source TEXT NOT NULL,
                    user_label TEXT NOT NULL DEFAULT 'AUTO',
                    received_at TEXT NOT NULL,
                    UNIQUE(device_model, session_id, client_event_id)
                )
                """
            )
            conn.commit()

    def upsert_memory(self, payload: Dict[str, Any]) -> Tuple[int, bool]:
        client_id = int(payload.get("client_memory_id", 0))
        device_model = str(payload.get("device_model", "UnknownAndroid")).strip() or "UnknownAndroid"
        app_version = str(payload.get("app_version", "1.0")).strip() or "1.0"
        timestamp_ms = int(payload.get("timestamp_ms", int(datetime.now().timestamp() * 1000)))
        source_label = str(payload.get("source_label", "Camera"))
        event_type = str(payload.get("event_type", "manual_capture"))
        risk_level = str(payload.get("risk_level", "SAFE"))
        fog_score = float(payload.get("fog_score", 0.0))
        objects_csv = str(payload.get("objects_csv", "none"))
        tags_csv = str(payload.get("tags_csv", ""))
        summary_vi = str(payload.get("summary_vi", ""))
        gps_label = str(payload.get("gps_label", "GPS: N/A"))
        acceptance = str(payload.get("acceptance_status", "ACCEPTED")).upper()
        if acceptance not in ("PENDING", "ACCEPTED", "REJECTED"):
            acceptance = "PENDING"
        detections_json = payload.get("detections_json", "[]")
        if not isinstance(detections_json, str):
            detections_json = json.dumps(detections_json, ensure_ascii=False)

        safe_dev = re.sub(r"[^a-zA-Z0-9_-]+", "_", device_model)[:24]
        safe_evt = re.sub(r"[^a-zA-Z0-9_-]+", "_", event_type)[:24]
        image_filename = f"{safe_dev}_{client_id}_{timestamp_ms}_{safe_evt}.jpg"
        image_b64 = str(payload.get("image_base64", ""))
        if image_b64:
            if "," in image_b64 and image_b64.startswith("data:"):
                image_b64 = image_b64.split(",", 1)[1]
            img_bytes = base64.b64decode(image_b64)
            img_path = os.path.join(self.images_dir, image_filename)
            with open(img_path, "wb") as f:
                f.write(img_bytes)
        else:
            image_filename = ""

        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, image_filename FROM synced_memories WHERE device_model = ? AND client_memory_id = ?",
                (device_model, client_id),
            ).fetchone()
            if existing:
                keep_img = image_filename or existing["image_filename"]
                conn.execute(
                    """
                    UPDATE synced_memories
                    SET app_version = ?, timestamp_ms = ?, source_label = ?, event_type = ?,
                        risk_level = ?, fog_score = ?, objects_csv = ?, tags_csv = ?,
                        summary_vi = ?, gps_label = ?, acceptance_status = ?, detections_json = ?,
                        image_filename = ?, received_at = ?
                    WHERE id = ?
                    """,
                    (
                        app_version,
                        timestamp_ms,
                        source_label,
                        event_type,
                        risk_level,
                        fog_score,
                        objects_csv,
                        tags_csv,
                        summary_vi,
                        gps_label,
                        acceptance,
                        detections_json,
                        keep_img,
                        now_iso,
                        existing["id"],
                    ),
                )
                conn.commit()
                return int(existing["id"]), False

            cur = conn.execute(
                """
                INSERT INTO synced_memories (
                    client_memory_id, device_model, app_version, timestamp_ms,
                    source_label, event_type, risk_level, fog_score,
                    objects_csv, tags_csv, summary_vi, gps_label,
                    acceptance_status, detections_json, image_filename, received_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    client_id,
                    device_model,
                    app_version,
                    timestamp_ms,
                    source_label,
                    event_type,
                    risk_level,
                    fog_score,
                    objects_csv,
                    tags_csv,
                    summary_vi,
                    gps_label,
                    acceptance,
                    detections_json,
                    image_filename,
                    now_iso,
                ),
            )
            conn.commit()
            return int(cur.lastrowid), True

    def list_memories(self, acceptance: str = "") -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if acceptance:
                rows = conn.execute(
                    "SELECT * FROM synced_memories WHERE acceptance_status = ? ORDER BY id DESC",
                    (acceptance.upper(),),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM synced_memories ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    def update_acceptance(self, memory_id: int, status: str) -> bool:
        status_u = status.upper()
        if status_u not in ("PENDING", "ACCEPTED", "REJECTED"):
            return False
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE synced_memories SET acceptance_status = ? WHERE id = ?",
                (status_u, memory_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def stats(self) -> Dict[str, int]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM synced_memories").fetchone()[0]
            accepted = conn.execute(
                "SELECT COUNT(*) FROM synced_memories WHERE acceptance_status = 'ACCEPTED'"
            ).fetchone()[0]
            rejected = conn.execute(
                "SELECT COUNT(*) FROM synced_memories WHERE acceptance_status = 'REJECTED'"
            ).fetchone()[0]
            pending = conn.execute(
                "SELECT COUNT(*) FROM synced_memories WHERE acceptance_status = 'PENDING'"
            ).fetchone()[0]
        return {"total": total, "accepted": accepted, "rejected": rejected, "pending": pending}

    def export_accepted_for_training(self) -> Dict[str, Any]:
        """Export ACCEPTED images into datasets/external_samples/ for next YOLO retrain."""
        ext_dir = os.path.join(self.root_dir, "datasets", "external_samples")
        accepted_dir = os.path.join(ext_dir, "server_accepted")
        bg_dir = os.path.join(ext_dir, "backgrounds")
        os.makedirs(accepted_dir, exist_ok=True)
        os.makedirs(bg_dir, exist_ok=True)

        items = self.list_memories()
        exported_accepted = 0
        exported_bg = 0
        manifest: List[Dict[str, Any]] = []

        for row in items:
            img_name = row.get("image_filename") or ""
            if not img_name:
                continue
            src = os.path.join(self.images_dir, img_name)
            if not os.path.exists(src):
                continue

            if row["acceptance_status"] == "ACCEPTED":
                shutil.copy2(src, os.path.join(accepted_dir, img_name))
                exported_accepted += 1
                manifest.append(row)
            elif row["acceptance_status"] == "REJECTED":
                # False-positive rejections become negative background samples
                shutil.copy2(src, os.path.join(bg_dir, f"fp_{img_name}"))
                exported_bg += 1

        manifest_path = os.path.join(accepted_dir, "accepted_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

        return {
            "exported_accepted": exported_accepted,
            "exported_backgrounds": exported_bg,
            "accepted_dir": accepted_dir,
            "backgrounds_dir": bg_dir,
        }

    def upsert_field_events(self, payload: Dict[str, Any]) -> Dict[str, int]:
        device_model = str(payload.get("device_model", "UnknownAndroid")).strip() or "UnknownAndroid"
        app_version = str(payload.get("app_version", "1.2.0")).strip() or "1.2.0"
        events = payload.get("events", [])
        if not isinstance(events, list):
            raise ValueError("events must be a list")

        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        inserted = 0
        updated = 0
        with self._connect() as conn:
            for ev in events:
                if not isinstance(ev, dict):
                    continue
                client_eid = int(ev.get("client_event_id", 0))
                session_id = str(ev.get("session_id", "trip_default")).strip() or "trip_default"
                timestamp_ms = int(ev.get("timestamp_ms", int(datetime.now().timestamp() * 1000)))
                lat = float(ev.get("latitude", 0.0))
                lon = float(ev.get("longitude", 0.0))
                speed_kmh = int(ev.get("speed_kmh", 0))
                risk_level = str(ev.get("risk_level", "SAFE"))
                nearest_m = float(ev.get("nearest_meters", -1.0))
                ttc_s = float(ev.get("ttc_seconds", 99.0))
                fog_score = float(ev.get("fog_score", 0.0))
                inf_ms = int(ev.get("inference_ms", 0))
                objects_csv = str(ev.get("objects_csv", "none"))
                radar_src = str(ev.get("radar_source", "CAM_ONLY"))
                user_label = str(ev.get("user_label", "AUTO")).upper()
                if user_label not in ("AUTO", "TP", "FP", "LATE"):
                    user_label = "AUTO"

                existing = conn.execute(
                    """
                    SELECT id FROM field_events
                    WHERE device_model = ? AND session_id = ? AND client_event_id = ?
                    """,
                    (device_model, session_id, client_eid),
                ).fetchone()
                if existing:
                    conn.execute(
                        """
                        UPDATE field_events
                        SET app_version = ?, timestamp_ms = ?, latitude = ?, longitude = ?,
                            speed_kmh = ?, risk_level = ?, nearest_meters = ?, ttc_seconds = ?,
                            fog_score = ?, inference_ms = ?, objects_csv = ?, radar_source = ?,
                            user_label = ?, received_at = ?
                        WHERE id = ?
                        """,
                        (
                            app_version, timestamp_ms, lat, lon, speed_kmh, risk_level,
                            nearest_m, ttc_s, fog_score, inf_ms, objects_csv, radar_src,
                            user_label, now_iso, existing["id"],
                        ),
                    )
                    updated += 1
                else:
                    conn.execute(
                        """
                        INSERT INTO field_events (
                            device_model, app_version, client_event_id, session_id,
                            timestamp_ms, latitude, longitude, speed_kmh, risk_level,
                            nearest_meters, ttc_seconds, fog_score, inference_ms,
                            objects_csv, radar_source, user_label, received_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            device_model, app_version, client_eid, session_id,
                            timestamp_ms, lat, lon, speed_kmh, risk_level,
                            nearest_m, ttc_s, fog_score, inf_ms,
                            objects_csv, radar_src, user_label, now_iso,
                        ),
                    )
                    inserted += 1
            conn.commit()
        return {"inserted": inserted, "updated": updated}

    def update_field_event_label(self, event_id: int, label: str) -> bool:
        norm = label.strip().upper()
        if norm not in ("AUTO", "TP", "FP", "LATE"):
            return False
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE field_events SET user_label = ? WHERE id = ?",
                (norm, event_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def list_field_events(self, session_id: str = "", limit: int = 200) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if session_id:
                rows = conn.execute(
                    "SELECT * FROM field_events WHERE session_id = ? ORDER BY timestamp_ms DESC, id DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM field_events ORDER BY timestamp_ms DESC, id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def field_trip_summary(self, session_id: str = "") -> Dict[str, Any]:
        with self._connect() as conn:
            where = "WHERE session_id = ?" if session_id else ""
            params: Tuple[Any, ...] = (session_id,) if session_id else ()
            rows = conn.execute(
                f"SELECT * FROM field_events {where} ORDER BY timestamp_ms ASC, id ASC",
                params,
            ).fetchall()
            sessions = [
                r["session_id"]
                for r in conn.execute(
                    "SELECT DISTINCT session_id FROM field_events ORDER BY session_id DESC"
                ).fetchall()
            ]

        total = len(rows)
        alerts = 0
        tp = 0
        fp = 0
        late = 0
        max_speed = 0
        inf_values: List[int] = []
        route_points: List[Dict[str, Any]] = []

        for r in rows:
            risk = r["risk_level"]
            lbl = r["user_label"]
            if risk in ("CAUTION", "DANGER"):
                alerts += 1
            if lbl == "TP":
                tp += 1
            elif lbl == "FP":
                fp += 1
            elif lbl == "LATE":
                late += 1
            spd = int(r["speed_kmh"])
            if spd > max_speed:
                max_speed = spd
            inf = int(r["inference_ms"])
            if inf > 0:
                inf_values.append(inf)
            lat = float(r["latitude"])
            lon = float(r["longitude"])
            if abs(lat) > 0.0001 or abs(lon) > 0.0001:
                route_points.append(
                    {
                        "lat": lat,
                        "lon": lon,
                        "speed_kmh": spd,
                        "risk": risk,
                        "label": lbl,
                    }
                )

        avg_inf = round(sum(inf_values) / len(inf_values), 1) if inf_values else 0.0
        avg_fps = round(1000.0 / avg_inf, 1) if avg_inf > 0 else 0.0
        precision_pct = round(100.0 * tp / (tp + fp), 1) if (tp + fp) > 0 else None
        recall_pct = round(100.0 * tp / (tp + late), 1) if (tp + late) > 0 else None

        return {
            "sessions": sessions,
            "selected_session": session_id,
            "total_events": total,
            "alerts_count": alerts,
            "tp_count": tp,
            "fp_count": fp,
            "late_count": late,
            "precision_pct": precision_pct,
            "recall_proxy_pct": recall_pct,
            "max_speed_kmh": max_speed,
            "avg_inference_ms": avg_inf,
            "avg_fps": avg_fps,
            "route_points": route_points[-400:],
        }

    def export_field_csv(self, session_id: str = "") -> str:
        with self._connect() as conn:
            if session_id:
                rows = conn.execute(
                    "SELECT * FROM field_events WHERE session_id = ? ORDER BY timestamp_ms ASC",
                    (session_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM field_events ORDER BY timestamp_ms ASC").fetchall()

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "id", "session_id", "device_model", "timestamp_ms", "latitude", "longitude",
            "speed_kmh", "risk_level", "nearest_meters", "ttc_seconds", "fog_score",
            "inference_ms", "objects_csv", "radar_source", "user_label", "received_at",
        ])
        for r in rows:
            writer.writerow([
                r["id"], r["session_id"], r["device_model"], r["timestamp_ms"],
                r["latitude"], r["longitude"], r["speed_kmh"], r["risk_level"],
                r["nearest_meters"], r["ttc_seconds"], r["fog_score"], r["inference_ms"],
                r["objects_csv"], r["radar_source"], r["user_label"], r["received_at"],
            ])
        return buf.getvalue()

    def _candidate_model_paths(self, model_name: str) -> List[str]:
        models_dir = os.path.join(self.root_dir, "models")
        assets_dir = os.path.join(self.root_dir, "android-app", "app", "src", "main", "assets")
        if model_name == "yolov8n.onnx":
            return [
                os.path.join(models_dir, "adventure_yolov8n.onnx"),
                os.path.join(models_dir, "yolov8n.onnx"),
                os.path.join(assets_dir, "yolov8n.onnx"),
            ]
        if model_name == "yolo26n_depth.onnx":
            return [
                os.path.join(models_dir, "yolo26n_depth.onnx"),
                os.path.join(assets_dir, "yolo26n_depth.onnx"),
            ]
        return []

    def resolve_ota_model_path(self, filename: str) -> Optional[str]:
        clean_name = os.path.basename(filename.strip())
        if clean_name != filename.strip() or clean_name not in self.ALLOWED_OTA_MODELS:
            return None
        for cand in self._candidate_model_paths(clean_name):
            if os.path.isfile(cand) and os.path.getsize(cand) > 0:
                return cand
        return None

    def _file_sha256(self, file_path: str) -> str:
        st = os.stat(file_path)
        cached = self._model_hash_cache.get(file_path)
        if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2]
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        digest = h.hexdigest()
        self._model_hash_cache[file_path] = (st.st_mtime_ns, st.st_size, digest)
        return digest

    def list_ota_models(self) -> List[Dict[str, Any]]:
        result: List[Dict[str, Any]] = []
        for name in self.ALLOWED_OTA_MODELS:
            fpath = self.resolve_ota_model_path(name)
            if not fpath:
                continue
            st = os.stat(fpath)
            result.append(
                {
                    "name": name,
                    "size_bytes": int(st.st_size),
                    "sha256": self._file_sha256(fpath),
                    "updated_at": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "source_path": os.path.relpath(fpath, self.root_dir).replace("\\", "/"),
                    "url": f"/models/{name}",
                }
            )
        return result


def make_handler(repo: SyncRepository):
    class SyncRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, data: Any) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html_text: str) -> None:
            raw = html_text.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 25 * 1024 * 1024:
                raise ValueError("Invalid Content-Length")
            body = self.rfile.read(length)
            return json.loads(body.decode("utf-8"))

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path == "/api/health":
                st = repo.stats()
                self._send_json(
                    HTTPStatus.OK,
                    {"status": "ok", "service": "adventure-copilot-sync", **st},
                )
                return

            if path == "/api/models":
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "models": repo.list_ota_models()},
                )
                return

            if path.startswith("/models/"):
                raw_name = path[len("/models/"):]
                fpath = repo.resolve_ota_model_path(raw_name)
                if not fpath or not os.path.exists(fpath):
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Model not found"})
                    return
                size = os.path.getsize(fpath)
                sha256_hex = repo._file_sha256(fpath)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(size))
                self.send_header("X-Model-Sha256", sha256_hex)
                self.end_headers()
                with open(fpath, "rb") as f:
                    while True:
                        chunk = f.read(262144)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                return

            if path == "/api/memories":
                acc = qs.get("acceptance", [""])[0]
                self._send_json(HTTPStatus.OK, {"items": repo.list_memories(acc), "stats": repo.stats()})
                return

            if path == "/api/field-trips":
                sid = qs.get("session_id", [""])[0]
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "summary": repo.field_trip_summary(sid),
                        "events": repo.list_field_events(sid, limit=200),
                    },
                )
                return

            if path == "/api/field-trips/export-csv":
                sid = qs.get("session_id", [""])[0]
                csv_data = repo.export_field_csv(sid).encode("utf-8-sig")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="field_trip_report.csv"')
                self.send_header("Content-Length", str(len(csv_data)))
                self.end_headers()
                self.wfile.write(csv_data)
                return

            if path.startswith("/images/"):
                fname = os.path.basename(path[len("/images/"):])
                fpath = os.path.join(repo.images_dir, fname)
                if not fname or not os.path.exists(fpath):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Image not found"})
                    return
                with open(fpath, "rb") as f:
                    data = f.read()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/":
                self._send_html(render_dashboard_html(repo))
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/memories":
                try:
                    payload = self._read_json_body()
                    row_id, created = repo.upsert_memory(payload)
                    self._send_json(
                        HTTPStatus.CREATED if created else HTTPStatus.OK,
                        {"ok": True, "server_id": row_id, "created": created},
                    )
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            m = re.match(r"^/api/memories/(\d+)/review$", path)
            if m:
                try:
                    payload = self._read_json_body()
                    ok = repo.update_acceptance(int(m.group(1)), str(payload.get("acceptance_status", "")))
                    self._send_json(
                        HTTPStatus.OK if ok else HTTPStatus.NOT_FOUND,
                        {"ok": ok},
                    )
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            if path == "/api/export-dataset":
                res = repo.export_accepted_for_training()
                self._send_json(HTTPStatus.OK, {"ok": True, **res})
                return

            if path == "/api/field-trips/events":
                try:
                    payload = self._read_json_body()
                    res = repo.upsert_field_events(payload)
                    self._send_json(HTTPStatus.CREATED, {"ok": True, **res})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            fm = re.match(r"^/api/field-trips/events/(\d+)/label$", path)
            if fm:
                try:
                    payload = self._read_json_body()
                    ok = repo.update_field_event_label(int(fm.group(1)), str(payload.get("user_label", "")))
                    self._send_json(HTTPStatus.OK if ok else HTTPStatus.NOT_FOUND, {"ok": ok})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return SyncRequestHandler


def render_dashboard_html(repo: SyncRepository) -> str:
    st = repo.stats()
    ft = repo.field_trip_summary()
    ota_models = repo.list_ota_models()
    ota_summary = " | ".join(
        f"{html.escape(m['name'])} ({m['size_bytes'] / (1024 * 1024):.1f}MB, {m['sha256'][:8]})"
        for m in ota_models
    ) or "Chưa có file ONNX"
    field_events = repo.list_field_events(limit=60)
    items = repo.list_memories()

    prec_str = f"{ft['precision_pct']}%" if ft["precision_pct"] is not None else "--"
    rec_str = f"{ft['recall_proxy_pct']}%" if ft["recall_proxy_pct"] is not None else "--"
    route_json = json.dumps(ft["route_points"], ensure_ascii=False)

    event_rows = []
    for ev in field_events[:25]:
        dist_s = f"{ev['nearest_meters']:.1f}m" if ev["nearest_meters"] > 0 else "--"
        ttc_s = f"{ev['ttc_seconds']:.1f}s" if ev["ttc_seconds"] < 90 else "--"
        event_rows.append(
            f"""
            <tr>
              <td>#{ev['id']}</td>
              <td>{html.escape(ev['session_id'])}</td>
              <td>{ev['speed_kmh']} km/h</td>
              <td><span class="badge risk-{html.escape(ev['risk_level'])}">{html.escape(ev['risk_level'])}</span></td>
              <td>{dist_s} / {ttc_s}</td>
              <td>{html.escape(ev['objects_csv'])}</td>
              <td>{html.escape(ev['radar_source'])}</td>
              <td><span class="badge lbl-{html.escape(ev['user_label'])}">{html.escape(ev['user_label'])}</span></td>
              <td>
                <button class="mini" onclick="tagField({ev['id']}, 'TP')">TP</button>
                <button class="mini reject" onclick="tagField({ev['id']}, 'FP')">FP</button>
                <button class="mini warn" onclick="tagField({ev['id']}, 'LATE')">LATE</button>
              </td>
            </tr>
            """
        )
    events_html = "\n".join(event_rows) if event_rows else "<tr><td colspan='9'>Chưa có log thực địa từ điện thoại.</td></tr>"

    cards = []
    for it in items[:100]:
        img_tag = (
            f'<img src="/images/{html.escape(it["image_filename"])}" alt="capture" />'
            if it["image_filename"]
            else ""
        )
        cards.append(
            f"""
            <div class="card">
              {img_tag}
              <div class="meta">
                <span class="badge {html.escape(it['acceptance_status'])}">{html.escape(it['acceptance_status'])}</span>
                <span class="badge risk-{html.escape(it['risk_level'])}">{html.escape(it['risk_level'])}</span>
                <b>#{it['id']} {html.escape(it['event_type'])}</b>
                <p>{html.escape(it['summary_vi'])}</p>
                <small>{html.escape(it['device_model'])} | Sương: {it['fog_score']:.2f} | {html.escape(it['gps_label'])} | {html.escape(it['received_at'])}</small>
                <div class="actions">
                  <button onclick="review({it['id']}, 'ACCEPTED')">Nghiệm thu ĐẠT</button>
                  <button class="reject" onclick="review({it['id']}, 'REJECTED')">Báo giả (Loại)</button>
                </div>
              </div>
            </div>
            """
        )

    cards_html = "\n".join(cards) if cards else "<p>Chưa có dữ liệu đồng bộ từ điện thoại.</p>"
    return f"""<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8"/>
  <title>Adventure AI Copilot - Trung Tâm Nghiệm Thu Thực Địa</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #0f1218; color: #e8ecf4; margin: 0; padding: 20px; }}
    .top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 18px; }}
    .stats span {{ background: #1d2230; padding: 6px 12px; border-radius: 8px; margin-right: 8px; display:inline-block; margin-top:4px; font-size: 13px; }}
    .panel {{ background: #151922; border: 1px solid #2b3245; border-radius: 10px; padding: 14px; margin-bottom: 18px; }}
    .field-grid {{ display: grid; grid-template-columns: 340px 1fr; gap: 14px; align-items: start; }}
    @media (max-width: 900px) {{ .field-grid {{ grid-template-columns: 1fr; }} }}
    canvas#routeCanvas {{ width: 100%; height: 220px; background: #0b0d13; border-radius: 8px; border: 1px solid #262d3f; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
    th, td {{ padding: 6px 8px; border-bottom: 1px solid #252b3b; text-align: left; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 14px; }}
    .card {{ background: #171b24; border: 1px solid #2b3245; border-radius: 10px; overflow: hidden; }}
    .card img {{ width: 100%; height: 190px; object-fit: cover; background: #000; }}
    .meta {{ padding: 12px; }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 5px; font-size: 11px; font-weight: 700; margin-right: 4px; }}
    .ACCEPTED, .lbl-TP {{ background: #1b5e20; color: #c8e6c9; }}
    .PENDING, .lbl-AUTO {{ background: #4a3c12; color: #ffe082; }}
    .REJECTED, .lbl-FP {{ background: #7f1d1d; color: #fecaca; }}
    .lbl-LATE {{ background: #6a1b9a; color: #f3e5f5; }}
    .risk-DANGER {{ background: #b71c1c; color: #fff; }}
    .risk-CAUTION {{ background: #e65100; color: #fff; }}
    .risk-SAFE {{ background: #2e7d32; color: #fff; }}
    .risk-LATE_MANUAL {{ background: #6a1b9a; color: #fff; }}
    button {{ background: #2563eb; color: #fff; border: none; padding: 7px 12px; border-radius: 6px; cursor: pointer; font-weight: 600; }}
    button.reject {{ background: #b91c1c; }}
    button.warn {{ background: #7e22ce; }}
    button.mini {{ padding: 3px 7px; font-size: 11px; margin-right: 2px; }}
    .actions {{ margin-top: 10px; display: flex; gap: 8px; }}
  </style>
</head>
<body>
  <div class="top">
    <div>
      <h2 style="margin:0;">Adventure AI Copilot — Trung Tâm Nghiệm Thu Thực Địa & Dữ Liệu</h2>
      <div class="stats" style="margin-top:8px;">
        <span>Ảnh: {st['total']} (Đạt: {st['accepted']} / Giả: {st['rejected']})</span>
        <span>Log thực địa: {ft['total_events']}</span>
        <span>TP: {ft['tp_count']} | FP: {ft['fp_count']} | Trễ/Lọt: {ft['late_count']}</span>
        <span>Precision thực địa: {prec_str} | Recall*: {rec_str}</span>
        <span>Max: {ft['max_speed_kmh']} km/h | AI TB: {ft['avg_inference_ms']}ms ({ft['avg_fps']} fps)</span>
        <span>OTA Models: {ota_summary}</span>
      </div>
    </div>
    <div style="display:flex; gap:8px; flex-wrap:wrap;">
      <button onclick="window.location='/api/field-trips/export-csv'">Tải CSV Thực Địa (KH&CN)</button>
      <button onclick="exportDataset()">Xuất Ảnh vào Dataset YOLO</button>
    </div>
  </div>

  <div class="panel">
    <h3 style="margin-top:0;">Bản Đồ Lộ Trình GPS & Bảng Đánh Giá Báo Đúng / Báo Giả / Bỏ Lọt</h3>
    <div class="field-grid">
      <div>
        <canvas id="routeCanvas" width="340" height="220"></canvas>
        <small style="color:#9aa4ba;">Xanh: An toàn • Vàng: Chú ý • Đỏ: Nguy hiểm • Tím: Bỏ lọt/Trễ</small>
      </div>
      <div style="overflow-x:auto; max-height:240px;">
        <table>
          <thead><tr><th>ID</th><th>Chuyến</th><th>Tốc độ</th><th>Mức</th><th>Gần / TTC</th><th>Đối tượng</th><th>Nguồn</th><th>Nhãn</th><th>Gán</th></tr></thead>
          <tbody>{events_html}</tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="grid">{cards_html}</div>
  <script>
    const routePoints = {route_json};
    (function drawRoute() {{
      const cv = document.getElementById('routeCanvas');
      if (!cv) return;
      const ctx = cv.getContext('2d');
      ctx.clearRect(0, 0, cv.width, cv.height);
      if (!routePoints.length) {{
        ctx.fillStyle = '#8a94a8';
        ctx.font = '13px system-ui';
        ctx.fillText('Chưa có tọa độ GPS thực địa', 70, 115);
        return;
      }}
      let minLat = 90, maxLat = -90, minLon = 180, maxLon = -180;
      for (const p of routePoints) {{
        if (p.lat < minLat) minLat = p.lat;
        if (p.lat > maxLat) maxLat = p.lat;
        if (p.lon < minLon) minLon = p.lon;
        if (p.lon > maxLon) maxLon = p.lon;
      }}
      const spanLat = Math.max(0.0005, maxLat - minLat);
      const spanLon = Math.max(0.0005, maxLon - minLon);
      const pad = 20;
      const toXY = (p) => [
        pad + ((p.lon - minLon) / spanLon) * (cv.width - pad * 2),
        cv.height - pad - ((p.lat - minLat) / spanLat) * (cv.height - pad * 2)
      ];
      ctx.strokeStyle = '#334155';
      ctx.lineWidth = 2;
      ctx.beginPath();
      routePoints.forEach((p, idx) => {{
        const [x, y] = toXY(p);
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }});
      ctx.stroke();
      for (const p of routePoints) {{
        const [x, y] = toXY(p);
        ctx.fillStyle = p.label === 'LATE' ? '#a855f7'
          : (p.risk === 'DANGER' ? '#ef4444'
          : (p.risk === 'CAUTION' ? '#f59e0b' : '#22c55e'));
        ctx.beginPath();
        ctx.arc(x, y, p.risk === 'SAFE' ? 2.5 : 4.5, 0, Math.PI * 2);
        ctx.fill();
      }}
    }})();

    async function review(id, status) {{
      await fetch('/api/memories/' + id + '/review', {{
        method: 'POST',
        headers: {{'Content-Type': 'application/json'}},
        body: JSON.stringify({{acceptance_status: status}})
      }});
      location.reload();
    }}
    async function tagField(id, label) {{
      await fetch('/api/field-trips/events/' + id + '/label', {{
        method: 'POST',
        headers: {{'Content-Type': 'application/json'}},
        body: JSON.stringify({{user_label: label}})
      }});
      location.reload();
    }}
    async function exportDataset() {{
      const res = await fetch('/api/export-dataset', {{method: 'POST'}});
      const data = await res.json();
      alert('Đã xuất ' + data.exported_accepted + ' ảnh nghiệm thu & ' + data.exported_backgrounds + ' mẫu âm tính!');
    }}
  </script>
</body>
</html>"""


def detect_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


def main() -> None:
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="Run Adventure Copilot Acceptance Sync Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", default=os.path.join(root_dir, "server_data"))
    args = parser.parse_args()

    repo = SyncRepository(args.data_dir, root_dir)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(repo))
    lan_ip = detect_lan_ip()
    print(f"=== Adventure Copilot Sync Server dang chay ===")
    print(f"Dashboard Web (PC):     http://127.0.0.1:{args.port}")
    print(f"URL nhap tren Android:  http://{lan_ip}:{args.port}")
    print(f"Luu du lieu tai:        {repo.data_dir}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDa dung Sync Server.")
        server.server_close()


if __name__ == "__main__":
    main()
