"""Spectral Point-Cloud (Pseudo-LiDAR) + Radar Sensor Fusion + Camera PiP visualizer."""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np
import torch

from safety_warning import FrameAnalysis, RISK_COLORS, SafetyAnalyzer, estimate_distance_meters


@dataclass
class RadarTarget:
    target_id: int
    dist_m: float
    speed_mps: float
    angle_deg: float
    source: str = "SIM_DEPTH"


def parse_radar_packet(line: str) -> List[RadarTarget]:
    """Parse ASCII fusion packet: RADAR:id:dist:speed:angle;id2:dist:speed:angle."""
    line = line.strip()
    if not line.startswith("RADAR:"):
        return []
    payload = line[len("RADAR:"):]
    targets: List[RadarTarget] = []
    for chunk in payload.split(";"):
        parts = chunk.split(":")
        if len(parts) != 4:
            continue
        try:
            targets.append(
                RadarTarget(
                    target_id=int(parts[0]),
                    dist_m=float(parts[1]),
                    speed_mps=float(parts[2]),
                    angle_deg=float(parts[3]),
                    source="HW_RADAR",
                )
            )
        except ValueError:
            continue
    return targets


class MonocularDepthEstimator:
    """Computes normalized inverse depth [0..1] using MiDaS_small with fast gradient fallback."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.model = None
        self.transform = None
        try:
            self.model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
            self.model.to(self.device).eval()
            midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
            self.transform = midas_transforms.small_transform
        except Exception as exc:
            print(f"[Spectral] MiDaS unavailable ({exc}), using geometric depth fallback.")
            self.model = None

    def infer_inverse_depth(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        if self.model is not None and self.transform is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            input_batch = self.transform(rgb).to(self.device)
            with torch.no_grad():
                pred = self.model(input_batch)
                pred = torch.nn.functional.interpolate(
                    pred.unsqueeze(1),
                    size=(180, 320),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze()
            depth = pred.cpu().numpy()
            d_min, d_max = float(depth.min()), float(depth.max())
            norm = (depth - d_min) / max(d_max - d_min, 1e-6)
            return cv2.resize(norm.astype(np.float32), (w, h))

        # Geometric fallback: lower pixels + high local edge density appear closer
        y_grid = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        grad = np.repeat(y_grid, w, axis=1)
        return grad


class SpectralFusionVisualizer:
    """Renders 3D-style BEV Spectral Point Cloud + Camera PiP HUD."""

    def __init__(self, canvas_w: int = 1280, canvas_h: int = 720) -> None:
        self.cw = canvas_w
        self.ch = canvas_h
        self.depth_estimator = MonocularDepthEstimator()

    def build_targets_from_fusion(
        self,
        analysis: FrameAnalysis,
        inv_depth: np.ndarray,
        hw_targets: Optional[List[RadarTarget]] = None,
    ) -> List[RadarTarget]:
        if hw_targets:
            return hw_targets

        h, w = inv_depth.shape
        targets: List[RadarTarget] = []
        for idx, det in enumerate(analysis.detections, start=1):
            x1, y1, x2, y2 = det.bbox
            cx = int(0.5 * (x1 + x2))
            cy = int(min(h - 1, max(0, y1 + 0.65 * (y2 - y1))))
            patch = inv_depth[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            d_val = float(np.median(patch)) if patch.size > 0 else float(inv_depth[cy, min(w - 1, max(0, cx))])
            # Combine metric pinhole estimate (supports up to 120m) with MiDaS inverse depth cue
            pinhole_m = det.distance_m if det.distance_m > 0 else estimate_distance_meters(det.label, det.height_ratio)
            depth_m = max(1.5, min(120.0, 95.0 * (1.0 - 0.90 * d_val)))
            dist_m = max(1.5, min(120.0, 0.70 * pinhole_m + 0.30 * depth_m))
            angle_deg = ((cx / max(w, 1)) - 0.5) * 65.0
            targets.append(
                RadarTarget(
                    target_id=idx,
                    dist_m=round(dist_m, 1),
                    speed_mps=0.0,
                    angle_deg=round(angle_deg, 1),
                    source="DEPTH+YOLO",
                )
            )
        return targets

    def render_fusion_frame(
        self,
        raw_frame: np.ndarray,
        hud_frame: np.ndarray,
        analysis: FrameAnalysis,
        hw_targets: Optional[List[RadarTarget]] = None,
    ) -> Tuple[np.ndarray, List[RadarTarget]]:
        inv_depth = self.depth_estimator.infer_inverse_depth(raw_frame)
        targets = self.build_targets_from_fusion(analysis, inv_depth, hw_targets)

        canvas = np.full((self.ch, self.cw, 3), (12, 14, 18), dtype=np.uint8)
        self._draw_bev_point_cloud(canvas, raw_frame, inv_depth)
        self._draw_radar_grid_and_trajectory(canvas, analysis.overall_risk)
        self._draw_targets_on_bev(canvas, targets, analysis)
        self._draw_camera_pip(canvas, hud_frame, inv_depth)
        self._draw_telemetry_panel(canvas, analysis, targets)
        return canvas, targets

    def _draw_bev_point_cloud(
        self, canvas: np.ndarray, frame: np.ndarray, inv_depth: np.ndarray
    ) -> None:
        fh, fw = frame.shape[:2]
        # Downsample dense points to keep projection crisp and fast
        step = 5
        ys = np.arange(int(fh * 0.18), int(fh * 0.96), step)
        xs = np.arange(0, fw, step)
        grid_x, grid_y = np.meshgrid(xs, ys)

        d_vals = inv_depth[grid_y, grid_x]
        # Metric-like forward distance Z (1.5m near bottom/high inv_depth -> 115m far)
        z_m = np.clip(115.0 * (1.0 - d_vals * 0.96), 1.5, 115.0)
        # Lateral world X in meters based on perspective spread
        norm_x = (grid_x.astype(np.float32) / max(fw, 1)) - 0.5
        world_x_m = norm_x * (z_m * 0.90)

        # Bottom-to-Top BEV (ego motorcycle at bottom-center, 115m range):
        bev_cx = int(self.cw * 0.42)
        bev_bottom = self.ch - 36
        px_per_m_z = (self.ch - 100) / 115.0
        px_per_m_x = 8.5

        u = np.round(bev_cx + world_x_m * px_per_m_x).astype(np.int32)
        v = np.round(bev_bottom - z_m * px_per_m_z).astype(np.int32)

        valid = (u >= 210) & (u < self.cw - 10) & (v >= 20) & (v < bev_bottom)
        u_v = u[valid]
        v_v = v[valid]
        d_v = d_vals[valid]
        gy_v = grid_y[valid]

        # Spectral color: closer / elevated objects -> red/yellow; road/mid -> green; far -> blue
        elev_boost = np.clip(1.0 - (gy_v / max(fh, 1)), 0.0, 1.0) * 0.25
        spec = np.clip((d_v * 0.85 + elev_boost) * 255.0, 0, 255).astype(np.uint8)
        colors = cv2.applyColorMap(spec.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)

        # Draw 2x2 glowing spectral points
        canvas[v_v, u_v] = colors
        canvas[np.clip(v_v + 1, 0, self.ch - 1), u_v] = colors
        canvas[v_v, np.clip(u_v + 1, 0, self.cw - 1)] = colors

    def _draw_radar_grid_and_trajectory(self, canvas: np.ndarray, overall_risk: str) -> None:
        bev_cx = int(self.cw * 0.42)
        bev_bottom = self.ch - 36
        px_per_m_z = (self.ch - 100) / 115.0

        for dist_m in (10, 25, 50, 75, 100):
            r = int(dist_m * px_per_m_z)
            cv2.ellipse(
                canvas,
                (bev_cx, bev_bottom),
                (r, r),
                0,
                215,
                325,
                (45, 55, 68),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"{dist_m}m",
                (bev_cx + int(r * 0.55), bev_bottom - int(r * 0.82)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (120, 140, 165),
                1,
                cv2.LINE_AA,
            )

        # Trajectory corridor arrows up to 100m
        arrow_color = RISK_COLORS[overall_risk]
        for idx, dist_m in enumerate((6, 18, 35, 60, 85, 105), start=1):
            ay = int(bev_bottom - dist_m * px_per_m_z)
            pts = np.array(
                [[bev_cx, ay - 9], [bev_cx - 8, ay + 6], [bev_cx + 8, ay + 6]],
                dtype=np.int32,
            )
            c = RISK_COLORS["DANGER"] if dist_m <= 10 and overall_risk == "DANGER" else arrow_color
            cv2.fillPoly(canvas, [pts], c)
            cv2.putText(
                canvas,
                str(idx),
                (bev_cx + 12, ay + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (200, 215, 230),
                1,
                cv2.LINE_AA,
            )

        # Ego motorcycle icon
        cv2.rectangle(canvas, (bev_cx - 10, bev_bottom - 14), (bev_cx + 10, bev_bottom + 8), (255, 255, 255), -1)
        cv2.putText(canvas, "EGO", (bev_cx - 14, bev_bottom + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

    def _draw_targets_on_bev(
        self, canvas: np.ndarray, targets: List[RadarTarget], analysis: FrameAnalysis
    ) -> None:
        bev_cx = int(self.cw * 0.42)
        bev_bottom = self.ch - 36
        px_per_m_z = (self.ch - 100) / 115.0
        px_per_m_x = 8.5

        for idx, tgt in enumerate(targets):
            rad = np.deg2rad(tgt.angle_deg)
            tx = int(bev_cx + tgt.dist_m * np.sin(rad) * px_per_m_x)
            ty = int(bev_bottom - tgt.dist_m * np.cos(rad) * px_per_m_z)
            if not (210 <= tx < self.cw - 15 and 20 <= ty < bev_bottom):
                continue

            det_label = analysis.detections[idx].label if idx < len(analysis.detections) else "obstacle"
            det_risk = analysis.detections[idx].risk if idx < len(analysis.detections) else (
                "DANGER" if tgt.dist_m <= 6.0 else "CAUTION"
            )
            color = RISK_COLORS[det_risk]
            cv2.circle(canvas, (tx, ty), 10, color, 2)
            cv2.circle(canvas, (tx, ty), 4, color, -1)
            cv2.putText(
                canvas,
                f"{det_label} {tgt.dist_m:.1f}m",
                (tx + 12, ty + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    def _draw_camera_pip(
        self, canvas: np.ndarray, hud_frame: np.ndarray, inv_depth: np.ndarray
    ) -> None:
        # Top-right Real Camera PiP + Bottom-right Depth Spectrum Heatmap
        pip_w = 340
        fh, fw = hud_frame.shape[:2]
        pip_h = int(pip_w * fh / max(fw, 1))
        if pip_h > 340:
            pip_h = 340
            pip_w = int(pip_h * fw / max(fh, 1))

        x0 = self.cw - pip_w - 16
        y0 = 16
        pip_img = cv2.resize(hud_frame, (pip_w, pip_h))
        canvas[y0:y0 + pip_h, x0:x0 + pip_w] = pip_img
        cv2.rectangle(canvas, (x0, y0), (x0 + pip_w, y0 + pip_h), (80, 190, 255), 2)
        cv2.putText(canvas, "CAM REAL + AI HUD", (x0 + 8, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

        # Depth Spectrum Mini-Map below PiP
        dy0 = y0 + pip_h + 14
        if dy0 + pip_h < self.ch - 12:
            depth_u8 = np.clip(inv_depth * 255.0, 0, 255).astype(np.uint8)
            depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
            depth_small = cv2.resize(depth_color, (pip_w, pip_h))
            canvas[dy0:dy0 + pip_h, x0:x0 + pip_w] = depth_small
            cv2.rectangle(canvas, (x0, dy0), (x0 + pip_w, dy0 + pip_h), (120, 130, 150), 1)
            cv2.putText(canvas, "SPECTRAL DEPTH MAP", (x0 + 8, dy0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    def _draw_telemetry_panel(
        self, canvas: np.ndarray, analysis: FrameAnalysis, targets: List[RadarTarget]
    ) -> None:
        cv2.rectangle(canvas, (12, 12), (202, self.ch - 12), (20, 23, 30), -1)
        cv2.rectangle(canvas, (12, 12), (202, self.ch - 12), (48, 54, 68), 1)

        c = RISK_COLORS[analysis.overall_risk]
        cv2.putText(canvas, "SENSOR FUSION", (22, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 235, 245), 1)
        cv2.putText(canvas, f"RISK: {analysis.overall_risk}", (22, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.56, c, 2)
        cv2.putText(canvas, f"Time: {analysis.timestamp_sec:.1f}s", (22, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 200, 215), 1)
        cv2.putText(canvas, f"Fog : {analysis.fog_score:.2f}", (22, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 200, 215), 1)

        min_d = min((t.dist_m for t in targets), default=None)
        min_txt = f"{min_d:.1f} m" if min_d is not None else "--"
        cv2.putText(canvas, f"Nearest: {min_txt}", (22, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)

        cv2.putText(canvas, "Targets:", (22, 184), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (150, 180, 220), 1)
        for i, tgt in enumerate(targets[:8]):
            lbl = analysis.detections[i].label if i < len(analysis.detections) else "obj"
            cv2.putText(
                canvas,
                f"#{tgt.target_id} {lbl[:7]} {tgt.dist_m:.1f}m",
                (22, 208 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (215, 220, 230),
                1,
            )

        # Spectral legend at bottom left
        cv2.putText(canvas, "Pho khoang cach (100m):", (22, self.ch - 92), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 190, 205), 1)
        cv2.circle(canvas, (30, self.ch - 68), 5, (40, 40, 245), -1)
        cv2.putText(canvas, "Do: Rat gan (<10m)", (42, self.ch - 64), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (210, 210, 210), 1)
        cv2.circle(canvas, (30, self.ch - 48), 5, (0, 210, 255), -1)
        cv2.putText(canvas, "Vang: Canh bao (<100m)", (42, self.ch - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (210, 210, 210), 1)
        cv2.circle(canvas, (30, self.ch - 28), 5, (230, 160, 40), -1)
        cv2.putText(canvas, "Xanh: Xa / An toan", (42, self.ch - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (210, 210, 210), 1)
