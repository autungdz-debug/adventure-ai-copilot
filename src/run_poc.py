"""Run Safety Warning + Smart Capture PoC across real Tam Dao motorcycle videos."""

import argparse
import os
from typing import Dict, List
import cv2

from safety_warning import SafetyAnalyzer, resolve_default_model
from smart_capture import SmartMemoryStore
from video_utils import discover_unique_videos


def process_video(
    video_path: str,
    analyzer: SafetyAnalyzer,
    memory_store: SmartMemoryStore,
    out_videos_dir: str,
) -> Dict[str, object]:
    name = os.path.basename(video_path)
    stem = os.path.splitext(name)[0][:24]
    out_video_path = os.path.join(out_videos_dir, f"{stem}_analyzed.mp4")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_video_path, fourcc, fps, (width, height))

    analyzer.reset_temporal_state()
    memory_store.reset_cooldowns()

    risk_counts = {"SAFE": 0, "CAUTION": 0, "DANGER": 0}
    foggy_frames = 0
    inattention_frames = 0
    captures_count = 0
    detected_classes: Dict[str, int] = {}

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        analysis, hud_frame = analyzer.analyze_frame(frame, idx, fps)
        writer.write(hud_frame)

        risk_counts[analysis.overall_risk] += 1
        if analysis.is_foggy:
            foggy_frames += 1
        if analysis.inattention_alert:
            inattention_frames += 1
        for d in analysis.detections:
            detected_classes[d.label] = detected_classes.get(d.label, 0) + 1

        if memory_store.evaluate_and_capture(name, frame, hud_frame, analysis) is not None:
            captures_count += 1

        idx += 1

    cap.release()
    writer.release()

    return {
        "video_name": name,
        "output_video": out_video_path,
        "resolution": f"{width}x{height}",
        "fps": round(fps, 2),
        "frames": idx or total_frames,
        "duration_sec": round(idx / max(fps, 1.0), 1),
        "risk_counts": risk_counts,
        "foggy_frames": foggy_frames,
        "inattention_frames": inattention_frames,
        "captures_count": captures_count,
        "detected_classes": detected_classes,
    }


def write_report(
    summaries: List[Dict[str, object]],
    skipped: List[str],
    output_dir: str,
    model_path: str = "",
) -> str:
    report_path = os.path.join(output_dir, "report.md")
    lines = [
        "# Báo Cáo Chạy Thử Nghiệm (PoC Giai Đoạn 1)",
        "",
        "## 1. Tổng hợp kết quả phân tích video",
        "",
    ]
    if model_path:
        lines.append(f"- **Mô hình sử dụng:** `{os.path.basename(model_path)}`")
    if skipped:
        lines.append(
            "- **File trùng nội dung đã bỏ qua:** "
            + ", ".join(os.path.basename(p) for p in skipped)
        )
    if model_path or skipped:
        lines.append("")

    for s in summaries:
        rc = s["risk_counts"]
        classes_str = (
            ", ".join(f"`{k}` ({v})" for k, v in sorted(s["detected_classes"].items()))
            if s["detected_classes"]
            else "Không phát hiện"
        )
        lines.extend(
            [
                f"### {s['video_name']}",
                f"- **Thông số:** {s['resolution']} @ {s['fps']} fps | {s['frames']} frames ({s['duration_sec']}s)",
                f"- **Phân bố cảnh báo:** SAFE={rc['SAFE']} | CAUTION={rc['CAUTION']} | DANGER={rc['DANGER']}",
                f"- **Khung hình sương mù (CLAHE bật):** {s['foggy_frames']} / {s['frames']}",
                f"- **Khung hình cảnh báo mất tập trung (quay đầu):** {s['inattention_frames']} / {s['frames']}",
                f"- **Số ảnh Smart Capture đã lưu:** {s['captures_count']}",
                f"- **Đối tượng nhận diện:** {classes_str}",
                f"- **Video kết quả:** `{os.path.basename(s['output_video'])}`",
                "",
            ]
        )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Motorcycle ADAS + Smart Capture PoC")
    parser.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    parser.add_argument("--model", default="")
    parser.add_argument("--open-vocab", action="store_true", help="Use YOLOWorld open-vocabulary detector")
    parser.add_argument("--no-horizon-zoom", action="store_true", help="Disable dual-pass far-range horizon zoom")
    args = parser.parse_args()

    output_dir = os.path.join(args.root, "outputs")
    out_videos_dir = os.path.join(output_dir, "videos")
    os.makedirs(out_videos_dir, exist_ok=True)

    videos, skipped = discover_unique_videos(args.root)
    if skipped:
        print("Skipped duplicate videos:", [os.path.basename(p) for p in skipped])
    if not videos:
        print("No .mp4 videos found in", args.root)
        return

    model_path = args.model or resolve_default_model(args.root, open_vocab=args.open_vocab)
    print("Using model:", model_path)
    analyzer = SafetyAnalyzer(
        model_path=model_path,
        enable_horizon_zoom=not args.no_horizon_zoom,
        open_vocab=args.open_vocab,
    )
    memory_store = SmartMemoryStore(output_dir=output_dir, reset_db=True)

    summaries: List[Dict[str, object]] = []
    for vp in videos:
        print(f"Processing {os.path.basename(vp)} ...")
        summary = process_video(vp, analyzer, memory_store, out_videos_dir)
        summaries.append(summary)
        print(
            f"  Done: {summary['frames']} frames | risk={summary['risk_counts']} "
            f"| fog={summary['foggy_frames']} | inatt={summary['inattention_frames']} "
            f"| captures={summary['captures_count']}"
        )

    memory_store.flush()
    report_path = write_report(summaries, skipped, output_dir, model_path=model_path)
    print("Saved memory DB:", memory_store.db_path)
    print("Saved report:", report_path)


if __name__ == "__main__":
    main()
