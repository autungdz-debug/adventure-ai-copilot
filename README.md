# Hệ Thống Hỗ Trợ Lái Xe & AI Second Brain Cho Người Đi Phượt (Adventure AI Copilot)

Dự án kết hợp **Hỗ trợ an toàn lái xe máy (Motorcycle ADAS)**, **Mô hình Phổ Vật Chất & Sensor Fusion (Camera + Radar/LiDAR)** và **Bộ não thứ hai thông minh (AI Second Brain — Smart Capture & Recall)**, hướng tới khả năng chạy 100% offline trên điện thoại Android (**Redmi Note 12 Pro 4G**).

## Cấu trúc thư mục

- [docs/01-phan-tich-tinh-kha-thi-va-kien-truc.md](docs/01-phan-tich-tinh-kha-thi-va-kien-truc.md): Toàn bộ nội dung thảo luận về tính khả thi, phân tích video thực tế Tây Thiên – Tam Đảo, lựa chọn phần cứng, kiến trúc 3 tầng và lộ trình triển khai.
- [docs/02-thiet-ke-sensor-fusion-phan-cung.md](docs/02-thiet-ke-sensor-fusion-phan-cung.md): Thiết kế phần cứng **Radar mmWave (`HLK-LD2450`) + ToF (`VL53L5CX`) + ESP32 BLE** và giao thức hợp nhất `RADAR:...`.
- [docs/03-huong-dan-du-lieu-mau-va-huan-luyen.md](docs/03-huong-dan-du-lieu-mau-va-huan-luyen.md): Hướng dẫn chuẩn bị từng loại dữ liệu mẫu (video, ảnh có nhãn YOLO, mẫu âm tính/nền, log cảm biến Radar, dữ liệu Second Brain) và quy trình tự động train lại mô hình.
- `firmware/esp32_radar_bridge/esp32_radar_bridge.ino`: Firmware cầu nối ESP32 đọc cảm biến Radar và phát dữ liệu BLE sang Redmi Note 12 Pro 4G.
- `src/`: Mã nguồn trên PC (Python):
  - `video_utils.py`: Tự động quét video trong thư mục gốc, `New folder/`, `video mới/`, chống trùng SHA-256 và lọc nhiễu đầu xe/gương/mũ bảo hiểm (`is_ego_mount_box`).
  - `prepare_dataset.py`, `train_yolo.py`, `export_mobile.py`: Pipeline chuẩn bị tập dữ liệu train/val, fine-tune `YOLOv8n (320×320)`, đánh giá chỉ số trước/sau và xuất ONNX sang Android.
  - `safety_warning.py`: Phân tích sương mù (CLAHE dehaze), phát hiện vật cản (YOLO), vùng an toàn **4 tầng quét tầm xa 100m** (`horizon_100m`, `far_watch`, `caution`, `danger`), ước lượng khoảng cách mét theo chiều cao vật thể, tốc độ nở khung hình (`looming_rate`) & cảnh báo xoay đầu/mất tập trung (Optical Flow).
  - `spectral_fusion.py` & `run_spectral_demo.py`: Mô hình **Phổ Vật Chất / Điểm chiều sâu 3D BEV tầm quét 100m–115m** (MiDaS) + **Camera thực tế PiP** + hợp nhất mục tiêu Radar.
  - `live_pc_demo.py`: Chạy thử tương tác trên PC (Webcam, video trực tiếp, chế độ Phổ 3D và Smart Recall).
  - `smart_capture.py`: Tự động bắt khoảnh khắc (Blackbox rủi ro, Cảnh báo sớm 100m, Scenic View / quay ngắm cảnh, cảnh sương mù/giao thông) và lưu chỉ mục ký ức vào SQLite + JSON.
  - `sync_server.py` (chạy nhanh qua `run_sync_server.bat`): **Server nghiệm thu & đồng bộ dữ liệu** qua LAN/HTTP (`POST /api/memories`, Web Dashboard duyệt nghiệm thu, xuất mẫu đạt/báo giả về `datasets/external_samples/`).
  - `run_poc.py`: Chạy pipeline trên các video thực tế trong thư mục gốc và xuất video HUD + ảnh chụp thông minh vào `outputs/`.
  - `recall_cli.py`: Công cụ dòng lệnh truy vấn nhanh ký ức hành trình từ `outputs/memory.db`.
- `android-app/`: Ứng dụng Android Kotlin hoàn chỉnh (`com.adventure.copilot`, `v1.2.0-100m-sync`) chạy On-Device bằng `ONNX Runtime` + `YOLOv8n (320×320)`.
  - Các file APK Release (ký bằng `android-app/keystore/adventure-release.jks`) xuất ra tại `apk_cai_dat/` thông qua `.\build_all_apks.ps1`.
  - Hỗ trợ: CameraX trực tiếp, **Camera ngoài USB UVC (Camera2 External)**, kiểm thử trên video `.mp4`, quét 3 tầng tầm xa **100m** + tăng tương phản khử sương, chế độ **Phổ 3D (10–100m) + Camera PiP** (`SpectralFusionView`), kết nối **Radar BLE** (`RadarBleClient`), cảm biến con quay hồi chuyển, còi bíp + giọng nói TTS tiếng Việt, bộ nhớ AI Second Brain (SQLite + duyệt nghiệm thu + **đồng bộ lên Server**), **Foreground Service** chạy nền và **chế độ Cam độc lập tự khởi động (`BootReceiver`)**.
- `tests/test_adas_pipeline.py` & `run_all_tests.ps1`: Bộ kiểm thử tự động cho Python (100m ADAS, Spectral, Sync Server) và Android (Debug + Release JVM unit tests).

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
```
