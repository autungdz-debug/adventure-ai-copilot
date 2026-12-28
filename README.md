# Hệ Thống Hỗ Trợ Lái Xe & AI Second Brain Cho Người Đi Phượt (Adventure AI Copilot)

Dự án kết hợp **Hỗ trợ an toàn lái xe máy (Motorcycle ADAS)**, **Mô hình Phổ Vật Chất & Sensor Fusion (Camera + Radar/LiDAR)** và **Bộ não thứ hai thông minh (AI Second Brain — Smart Capture & Recall)**, hướng tới khả năng chạy 100% offline trên điện thoại Android (**Redmi Note 12 Pro 4G**).

## Cấu trúc thư mục

- [docs/01-phan-tich-tinh-kha-thi-va-kien-truc.md](docs/01-phan-tich-tinh-kha-thi-va-kien-truc.md): Toàn bộ nội dung thảo luận về tính khả thi, phân tích video thực tế Tây Thiên – Tam Đảo, lựa chọn phần cứng, kiến trúc 3 tầng và lộ trình triển khai.
- [docs/02-thiet-ke-sensor-fusion-phan-cung.md](docs/02-thiet-ke-sensor-fusion-phan-cung.md): Thiết kế phần cứng **Radar mmWave (`HLK-LD2450`) + ToF (`VL53L5CX`) + ESP32 BLE** và giao thức hợp nhất `RADAR:...`.
- [docs/03-huong-dan-du-lieu-mau-va-huan-luyen.md](docs/03-huong-dan-du-lieu-mau-va-huan-luyen.md): Hướng dẫn chuẩn bị từng loại dữ liệu mẫu (video, ảnh có nhãn YOLO, mẫu âm tính/nền, log cảm biến Radar, dữ liệu Second Brain) và quy trình tự động train lại mô hình.
- [docs/04-bao-cao-kiem-thu-va-khac-phuc-loi.md](docs/04-bao-cao-kiem-thu-va-khac-phuc-loi.md): Tổng hợp kết quả kiểm thử tự động, đóng gói APK và các lỗi đã khắc phục qua các phiên bản.
- [docs/07-bao-cao-nang-cap-model-khoang-cach.md](docs/07-bao-cao-nang-cap-model-khoang-cach.md): Báo cáo kỹ thuật nâng cấp mô hình chẩn đoán khoảng cách (`calibrated_geometry`, `yolo26n-depth`, `midas_calibrated`, `hybrid_kalman`), xuất ONNX và đối chiếu định lượng trước/sau.
- [docs/08-bao-cao-phien-boost-va-sua-chua.md](docs/08-bao-cao-phien-boost-va-sua-chua.md): Báo cáo quy trình `/boost`, nhật ký 3 phiên (`boost-01-baseline`, `boost-02-post-upgrade`, `boost-03-final`) và ma trận sửa chữa lỗi.
- `firmware/esp32_radar_bridge/esp32_radar_bridge.ino`: Firmware cầu nối ESP32 đọc cảm biến Radar và phát dữ liệu BLE sang Redmi Note 12 Pro 4G.
- `src/`: Mã nguồn trên PC (Python):
  - `video_utils.py`: Tự động quét video trong thư mục gốc, `New folder/`, `video mới/`, chống trùng SHA-256 và lọc nhiễu đầu xe/gương/mũ bảo hiểm (`is_ego_mount_box`).
  - `prepare_dataset.py`, `train_yolo.py`, `export_mobile.py`: Pipeline chuẩn bị tập dữ liệu train/val, fine-tune `YOLOv8n (320×320)`, đánh giá chỉ số trước/sau và xuất ONNX sang Android.
  - `safety_warning.py`: Phân tích sương mù (CLAHE dehaze), phát hiện vật cản (YOLO), vùng an toàn **4 tầng quét tầm xa 100m** (`horizon_100m`, `far_watch`, `caution`, `danger`), tích hợp `cross_class_nms`, `DepthSceneVerifier` (`yolo26n-depth.pt`), `DistanceDiagnosisEngine`, `TemporalBoxTracker` & cảnh báo xoay đầu/mất tập trung (Optical Flow).
  - `distance_models.py`: Động cơ chẩn đoán khoảng cách đa tín hiệu (`calibrated_geometry` bù tỷ lệ khung hình dọc/ngang + fallback bề rộng khi che khuất + mặt phẳng đường, `yolo26n-depth`, hiệu chuẩn `MiDaS` 2-point RANSAC) và bộ lọc `KalmanDistanceFilter1D` (`[d, v_rel]` kèm innovation gating).
  - `distance_benchmark.py`: Bộ benchmark định lượng độ chính xác chẩn đoán khoảng cách (240 mẫu tổng hợp có Ground Truth 3D + chẩn đoán phi-GT trên video thực tế Tam Đảo).
  - `boost_session.py` (chạy qua `.\run_boost.ps1`): Trình chạy phiên phân tích & kiểm thử tự động `/boost` (4 pha: Static/AST Audit, Python + Android Unit Tests, Distance Benchmark, Real-Video Smoke), xuất báo cáo vào `outputs/boost_sessions/`.
  - `spectral_fusion.py` & `run_spectral_demo.py`: Mô hình **Phổ Vật Chất / Điểm chiều sâu 3D BEV tầm quét 100m–115m** (`yolo26n-depth` / `MiDaS` hiệu chuẩn) + **Camera thực tế PiP** + hợp nhất mục tiêu Radar theo tọa độ không gian `(angle_deg, dist_m)`.
  - `live_pc_demo.py`: Chạy thử tương tác trên PC (Webcam, video trực tiếp, chế độ Phổ 3D và Smart Recall).
  - `smart_capture.py`: Tự động bắt khoảnh khắc (Blackbox rủi ro, Cảnh báo sớm 100m, Scenic View / quay ngắm cảnh, cảnh sương mù/giao thông) và lưu chỉ mục ký ức vào SQLite + JSON.
  - `sync_server.py` (chạy nhanh qua `run_sync_server.bat`): **Server nghiệm thu & đồng bộ dữ liệu** qua LAN/HTTP (`POST /api/memories`, Web Dashboard duyệt nghiệm thu, xuất mẫu đạt/báo giả về `datasets/external_samples/`).
  - `run_poc.py`: Chạy pipeline trên các video thực tế trong thư mục gốc và xuất video HUD + ảnh chụp thông minh vào `outputs/`.
  - `recall_cli.py`: Công cụ dòng lệnh truy vấn nhanh ký ức hành trình từ `outputs/memory.db`.
- `android-app/`: Ứng dụng Android Kotlin hoàn chỉnh (`com.adventure.copilot`, `v1.2.0-100m-sync`) chạy On-Device bằng `ONNX Runtime` + `YOLOv8n (320×320)`.
  - Các file APK Release (ký bằng `android-app/keystore/adventure-release.jks`) xuất ra tại `apk_cai_dat/` thông qua `.\build_all_apks.ps1`.
  - Hỗ trợ: CameraX trực tiếp, **Camera ngoài USB UVC (Camera2 External)**, kiểm thử trên video `.mp4`, quét 3 tầng tầm xa **100m** + tăng tương phản khử sương, chế độ **Phổ 3D (10–100m) + Camera PiP** (`SpectralFusionView`), kết nối **Radar BLE** (`RadarBleClient`), cảm biến con quay hồi chuyển, còi bíp + giọng nói TTS tiếng Việt, bộ nhớ AI Second Brain (SQLite + duyệt nghiệm thu + **đồng bộ lên Server**), **Foreground Service** chạy nền và **chế độ Cam độc lập tự khởi động (`BootReceiver`)**.
- `tests/test_adas_pipeline.py` & `run_all_tests.ps1`: Bộ kiểm thử tự động cho Python (**20 tests**: 100m ADAS, Distance/Kalman, EMA Depth & Horizon Fog, Spectral/ToF, Sync Server, `/boost` static audit) và Android (**17 Debug + 17 Release** JVM unit tests — `SafetyAndFusionTest`).
- `.agents/workflows/boost.md` & `run_boost.ps1`: Quy trình `/boost` phân tích tĩnh, kiểm thử, benchmark khoảng cách và smoke test video thực tế.

## Hướng dẫn chạy thử nghiệm (PC)

Môi trường yêu cầu Python 3.11+ với `opencv-python`, `ultralytics`, `numpy`, `pillow`, `timm`.

```powershell
# Cách nhanh nhất: mở menu chạy thử (Webcam / Video trực tiếp / Phổ 3D + PiP / Smart Recall)
.\run_pc_demo.bat

# Chạy tạo video Phổ Vật Chất + Camera PiP trên các video Tam Đảo
& "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe" src/run_spectral_demo.py

# Chạy chế độ Open-Vocabulary (YOLOWorld) bắt thêm biển báo VN, cọc tiêu, rào chắn, vật cản lạ
& "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe" src/live_pc_demo.py --video "New folder\1795856273230_280893360134707748_6805271962643469232.mp4" --open-vocab --spectral

# Chuẩn bị dữ liệu và train lại mô hình khi có video / dữ liệu mẫu mới
& "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe" src/prepare_dataset.py
& "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe" src/train_yolo.py
& "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe" src/export_mobile.py --sync-android

# Truy vấn lại ký ức sau khi xử lý video (Smart Recall)
& "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe" src/recall_cli.py --query "sương mù"

# Chạy benchmark chẩn đoán khoảng cách (Synthetic 240 mẫu + Video Tam Đảo)
& "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe" src/distance_benchmark.py --real-videos

# Chạy phiên phân tích & kiểm thử toàn diện /boost
.\run_boost.ps1 -Session "boost-03-final" -Mode "full"

# Chạy toàn bộ unit test Python & Android (Debug + Release)
.\run_all_tests.ps1
```
