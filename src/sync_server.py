"""Lightweight LAN/Cloud Acceptance & Telemetry Sync Server for Adventure AI Copilot."""

import argparse
import base64
from contextlib import closing
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import html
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

    def __init__(self, data_dir: str, root_dir: str) -> None:
        self.data_dir = os.path.abspath(data_dir)
        self.root_dir = os.path.abspath(root_dir)
        self.images_dir = os.path.join(self.data_dir, "images")
        os.makedirs(self.images_dir, exist_ok=True)
        self.db_path = os.path.join(self.data_dir, "server_memories.db")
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

            if path == "/api/memories":
                acc = qs.get("acceptance", [""])[0]
                self._send_json(HTTPStatus.OK, {"items": repo.list_memories(acc), "stats": repo.stats()})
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

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return SyncRequestHandler


def render_dashboard_html(repo: SyncRepository) -> str:
    st = repo.stats()
    items = repo.list_memories()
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
  <title>Adventure AI Copilot - Server Nghiệm Thu</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #0f1218; color: #e8ecf4; margin: 0; padding: 20px; }}
    .top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 18px; }}
    .stats span {{ background: #1d2230; padding: 6px 12px; border-radius: 8px; margin-right: 8px; font-size: 13px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 14px; }}
    .card {{ background: #171b24; border: 1px solid #2b3245; border-radius: 10px; overflow: hidden; }}
    .card img {{ width: 100%; height: 190px; object-fit: cover; background: #000; }}
    .meta {{ padding: 12px; }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 5px; font-size: 11px; font-weight: 700; margin-right: 4px; }}
    .ACCEPTED {{ background: #1b5e20; color: #c8e6c9; }}
    .PENDING {{ background: #4a3c12; color: #ffe082; }}
    .REJECTED {{ background: #7f1d1d; color: #fecaca; }}
    .risk-DANGER {{ background: #b71c1c; color: #fff; }}
    .risk-CAUTION {{ background: #e65100; color: #fff; }}
    .risk-SAFE {{ background: #2e7d32; color: #fff; }}
    button {{ background: #2563eb; color: #fff; border: none; padding: 7px 12px; border-radius: 6px; cursor: pointer; font-weight: 600; }}
    button.reject {{ background: #b91c1c; }}
    .actions {{ margin-top: 10px; display: flex; gap: 8px; }}
  </style>
</head>
<body>
  <div class="top">
    <div>
      <h2 style="margin:0;">Adventure AI Copilot — Server Nghiệm Thu Dữ Liệu</h2>
      <div class="stats" style="margin-top:8px;">
        <span>Tổng: {st['total']}</span>
        <span>Đã nghiệm thu: {st['accepted']}</span>
        <span>Chờ duyệt: {st['pending']}</span>
        <span>Báo giả: {st['rejected']}</span>
      </div>
    </div>
    <div>
      <button onclick="exportDataset()">Xuất dữ liệu vào Dataset YOLO</button>
    </div>
  </div>
  <div class="grid">{cards_html}</div>
  <script>
    async function review(id, status) {{
      await fetch('/api/memories/' + id + '/review', {{
        method: 'POST',
        headers: {{'Content-Type': 'application/json'}},
        body: JSON.stringify({{acceptance_status: status}})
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
