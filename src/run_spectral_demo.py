"""Generate Spectral Point-Cloud + Camera PiP fusion video or live preview on PC."""

import argparse
import os
import cv2

from safety_warning import SafetyAnalyzer, resolve_default_model
from spectral_fusion import SpectralFusionVisualizer
from video_utils import discover_unique_videos


def run_spectral_on_video(
    video_path: str,
    out_path: str,
    model_path: str,
    max_frames: int = 0,
    show_window: bool = False,
    open_vocab: bool = False,
    enable_horizon_zoom: bool = True,
) -> None:
    analyzer = SafetyAnalyzer(
        model_path=model_path,
        enable_horizon_zoom=enable_horizon_zoom,
        open_vocab=open_vocab,
    )
    visualizer = SpectralFusionVisualizer()

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (visualizer.cw, visualizer.ch))

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        analysis, hud = analyzer.analyze_frame(frame, idx, fps)
        pre_depth = getattr(analyzer, "last_depth_map", None)
        fusion_canvas, _ = visualizer.render_fusion_frame(
            frame, hud, analysis, precomputed_depth_map=pre_depth
        )
        writer.write(fusion_canvas)

        if show_window:
            cv2.imshow("Spectral Fusion + Camera PiP (Nhan Q de thoat)", fusion_canvas)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q"), 27):
                break

        idx += 1
        if max_frames > 0 and idx >= max_frames:
            break

    cap.release()
    writer.release()
    if show_window:
        cv2.destroyAllWindows()
    print(f"Saved spectral fusion video ({idx} frames): {out_path}")


def main() -> None:
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="Run Spectral Point-Cloud + Camera PiP demo")
    parser.add_argument("--video", default="", help="Specific .mp4 path (defaults to all unique videos)")
    parser.add_argument("--model", default="", help="Optional path to YOLO .pt weights")
    parser.add_argument("--open-vocab", action="store_true", help="Use YOLOWorld open-vocabulary detector")
    parser.add_argument("--no-horizon-zoom", action="store_true", help="Disable dual-pass far-range horizon zoom")
    parser.add_argument("--max-frames", type=int, default=180, help="Limit frames per video (0 = full)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip videos that already have spectral output")
    parser.add_argument("--show", action="store_true", help="Display live OpenCV window")
    args = parser.parse_args()

    out_dir = os.path.join(root_dir, "outputs", "spectral")
    os.makedirs(out_dir, exist_ok=True)
    model_path = args.model or resolve_default_model(root_dir, open_vocab=args.open_vocab)

    if args.video:
        videos = [args.video]
    else:
        videos, _ = discover_unique_videos(root_dir)

    for vp in videos:
        stem = os.path.splitext(os.path.basename(vp))[0][:24]
        out_path = os.path.join(out_dir, f"{stem}_spectral.mp4")
        if args.skip_existing and os.path.exists(out_path):
            print(f"Skipping existing spectral video: {out_path}")
            continue
        run_spectral_on_video(
            vp,
            out_path,
            model_path,
            max_frames=args.max_frames,
            show_window=args.show,
            open_vocab=args.open_vocab,
            enable_horizon_zoom=not args.no_horizon_zoom,
        )


if __name__ == "__main__":
    main()
