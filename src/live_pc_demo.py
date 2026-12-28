"""Interactive PC demo for Adventure AI Copilot (Webcam, Live Video HUD, and Smart Recall)."""

import argparse
import os
import threading
import time
import winsound
import cv2

from recall_cli import search_memories
from safety_warning import SafetyAnalyzer, resolve_default_model
from smart_capture import SmartMemoryStore
from spectral_fusion import SpectralFusionVisualizer
from video_utils import discover_unique_videos


class BeepPlayer:
    """Non-blocking danger alert beep with cooldown for Windows."""

    def __init__(self, cooldown_sec: float = 1.2) -> None:
        self.cooldown_sec = cooldown_sec
        self._last_beep = 0.0

    def trigger_if_needed(self, risk: str) -> None:
        if risk != "DANGER":
            return
        now = time.time()
        if now - self._last_beep < self.cooldown_sec:
            return
        self._last_beep = now
        threading.Thread(target=lambda: winsound.Beep(1400, 140), daemon=True).start()


def run_live_stream(
    source,
    source_name: str,
    root_dir: str,
    audio_enabled: bool = True,
    spectral_mode: bool = False,
    open_vocab: bool = False,
) -> None:
    model_path = resolve_default_model(root_dir, open_vocab=open_vocab)
    output_dir = os.path.join(root_dir, "outputs")
    analyzer = SafetyAnalyzer(model_path=model_path, open_vocab=open_vocab)
    memory_store = SmartMemoryStore(output_dir=output_dir)
    visualizer = SpectralFusionVisualizer() if spectral_mode else None
    beeper = BeepPlayer()

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Khong mo duoc nguon camera/video: {source}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1.0 or fps > 120.0:
        fps = 30.0

    win_name = f"Adventure AI Copilot - {source_name} (Nhan Q de thoat)"
    print(f"Dang chay: {source_name}. Nhan phim Q tren cua so video de dung.")

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        analysis, hud = analyzer.analyze_frame(frame, idx, fps)
        if audio_enabled:
            beeper.trigger_if_needed(analysis.overall_risk)

        memory_store.evaluate_and_capture(source_name, frame, hud, analysis)

        display_img = hud
        if visualizer is not None:
            pre_depth = getattr(analyzer, "last_depth_map", None)
            display_img, _ = visualizer.render_fusion_frame(
                frame, hud, analysis, precomputed_depth_map=pre_depth
            )

        # Resize preview if very tall portrait video so it fits nicely on laptop screens
        h, w = display_img.shape[:2]
        if h > 820:
            scale = 820.0 / h
            display_img = cv2.resize(display_img, (int(w * scale), 820))

        cv2.imshow(win_name, display_img)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        idx += 1

    cap.release()
    cv2.destroyAllWindows()
    memory_store.flush()
    print(f"Da dung. Du lieu ky uc da cap nhat tai: {memory_store.db_path}")


def interactive_menu(root_dir: str) -> None:
    while True:
        print("\n=== ADVENTURE AI COPILOT - CHAY THU TREN MAY TINH ===")
        print("1. Chay truc tiep bang Webcam / Camera gan may tinh")
        print("2. Chay thu truc tiep tren video Tam Dao (cua so thoi gian thuc)")
        print("3. Chay mo hinh Pho Vat Chat + Camera PiP tren video Tam Dao")
        print("4. Tim kiem ky uc da luu (Smart Recall)")
        print("5. Thoat")
        choice = input("Chon chuc nang (1-5): ").strip()

        if choice == "1":
            run_live_stream(0, "Webcam_PC", root_dir)
        elif choice in ("2", "3"):
            videos, _ = discover_unique_videos(root_dir)
            if not videos:
                print("Khong tim thay file .mp4 nao trong thu muc:", root_dir)
                continue
            print("\nChon video muon chay thu:")
            for i, vp in enumerate(videos, 1):
                print(f"  {i}. {os.path.basename(vp)}")
            pick = input(f"Nhap so (1-{len(videos)}): ").strip()
            if pick.isdigit() and 1 <= int(pick) <= len(videos):
                vp = videos[int(pick) - 1]
                run_live_stream(vp, os.path.basename(vp), root_dir, spectral_mode=(choice == "3"))
            else:
                print("Lua chon khong hop le.")
        elif choice == "4":
            q = input("Nhap tu khoa tim kiem (vi du: suong mu, nguy hiem, car, hoac bo trong): ").strip()
            db_path = os.path.join(root_dir, "outputs", "memory.db")
            search_memories(db_path, q)
        elif choice == "5":
            break
        else:
            print("Vui long chon 1-5.")


def main() -> None:
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="Interactive PC demo for Adventure AI Copilot")
    parser.add_argument("--webcam", action="store_true", help="Run directly on PC webcam")
    parser.add_argument("--video", default="", help="Run live preview on a specific video path")
    parser.add_argument("--spectral", action="store_true", help="Enable 3D Spectral Point-Cloud + PiP mode")
    parser.add_argument("--open-vocab", action="store_true", help="Use YOLOWorld open-vocabulary detector")
    args = parser.parse_args()

    if args.webcam:
        run_live_stream(0, "Webcam_PC", root_dir, spectral_mode=args.spectral, open_vocab=args.open_vocab)
    elif args.video:
        run_live_stream(args.video, os.path.basename(args.video), root_dir, spectral_mode=args.spectral, open_vocab=args.open_vocab)
    else:
        interactive_menu(root_dir)


if __name__ == "__main__":
    main()
