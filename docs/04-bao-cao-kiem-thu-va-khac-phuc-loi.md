# Báo Cáo Kiểm Thử, Nâng Cấp & Khắc Phục Lỗi (v1.2.0-100m-sync)

Ngày cập nhật: 05/12/2026

## 1. Các hạng mục nâng cấp đã hoàn thiện tuần tự

1. **Quét & Cảnh báo tầm xa 100m (PC + Android + Spectral BEV + Sensor Fusion):**
   - Bổ sung vùng quét sâu đường chân trời (`HORIZON_100M_POLY` + Pass 3 Deep-Horizon Telephoto Crop `[0.24..0.76] × [0.18..0.48]` để phóng đại điểm tụ đường phía trước).
   - Hiệu chuẩn công thức ước lượng khoảng cách mét theo chiều cao thực tế đối tượng (`estimate_distance_meters` / `SafetyCorridorEvaluator.estimateDistanceMeters`), mở rộng tầm đo từ `1.5m` lên tới `110m–130m`.
   - Bổ sung theo dõi tốc độ nở khung hình (`loomingRate`) và tăng tương phản khử sương trực tiếp trên tensor đầu vào của Android (`YoloOnnxDetector.kt`).
   - Mở rộng biểu đồ **Phổ 3D BEV** (`SpectralFusionVisualizer` & `SpectralFusionView`) lên các vòng cự ly `10m, 25m, 50m, 75m, 100m` và quy tắc hợp nhất `SensorFusionEngine` cho mục tiêu Radar tới `105m`.
2. **Server Nghiệm Thu & Đồng Bộ Dữ Liệu từ Điện Thoại (`src/sync_server.py` + Android Sync):**
   - Xây dựng HTTP Sync Server (`run_sync_server.bat`) kèm Web Dashboard tại cổng `8765`, API `GET /api/health`, `POST /api/memories`, `POST /api/memories/<id>/review`, `POST /api/export-dataset` (chống trùng theo `device_model + client_memory_id` và xuất ảnh nghiệm thu / báo giả sang `datasets/external_samples/` để retrain YOLO).
   - Nâng cấp `MemoryDbHelper` (DB v2 giữ nguyên dữ liệu cũ), bổ sung nút **Duyệt ĐẠT** / **Báo giả** trên từng thẻ ký ức và thanh cấu hình Server + **Đồng bộ** trong tab `Second Brain`.
3. **Đa thiết bị Android, Camera ngoài USB UVC & Chế độ Cam độc lập:**
   - Thêm `ExternalCameraHelper.kt` hỗ trợ chuyển sang Camera2 External (`LENS_FACING_EXTERNAL`) khi thiết bị Android hỗ trợ UVC qua OTG, kèm chẩn đoán rõ khi kernel máy chặn Camera2 External.
   - Thêm `CopilotForegroundService.kt` (giữ AI/BLE/GPS/Voice chạy nền ổn định trên Xiaomi, OPPO, Samsung, Vivo) và `BootReceiver.kt` (chế độ **Cam độc lập** tự mở app khi bật nguồn/cấp điện trên Smart Dashcam Android).
   - Bổ sung cơ chế fallback cho máy Android 8–9 không có API nhiệt `currentThermalStatus` và xử lý an toàn máy thiếu cảm biến Gyroscope (`NoGyro`).
   - Tạo Release Keystore riêng ([adventure-release.jks](file:///d:/Hệ%20thống%20hỗ%20trợ%20lái%20xe/android-app/keystore/adventure-release.jks)) và build 3 bản APK phân phối trong `apk_cai_dat/`.

---

## 2. Nhật ký lỗi phát hiện trong quá trình kiểm thử & Cách đã khắc phục

| STT | Lỗi phát hiện khi chạy test / PoC | Nguyên nhân gốc rễ | Cách đã khắc phục | Trạng thái sau sửa |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **`PermissionError: [WinError 32]` khóa file `memory.db` khi dọn thư mục test trên Windows** | Trong Python, `with sqlite3.connect(...) as conn:` chỉ commit/rollback transaction chứ **không đóng connection**, làm giữ file lock trên Windows trong `smart_capture.py` và `sync_server.py`. | Dùng `contextlib.closing(sqlite3.connect(...))` cho mọi kết nối SQLite trong `src/smart_capture.py` và `src/sync_server.py`. | **Đã khắc phục** (8/8 test Python pass) |
| 2 | **`ClassNotFoundException: com.adventure.copilot.SafetyAndFusionTest` khi chạy Gradle Unit Test** | Thư mục dự án có dấu tiếng Việt (`D:\Hệ thống hỗ trợ lái xe`); tiến trình con `Gradle Test Executor` trên Windows Java 17 đọc `@argfile` classpath theo bảng mã ANSI (CP1252) nên đường dẫn biến thành `D:\H? th?ng...`. | Bổ sung cấu hình UTF-8 trong `testOptions` (`build.gradle.kts`) và tạo script `run_all_tests.ps1` ánh xạ ổ đĩa ASCII tạm (`subst`) khi chạy Gradle test. | **Đã khắc phục** (6/6 test Android pass ở cả Debug & Release) |
| 3 | **Cảnh báo biên dịch Kotlin dư thừa trong `YoloOnnxDetector.kt:87`** | Khởi tạo biến `var backend = "CPU"` nhưng mọi nhánh `try/catch` đều gán lại giá trị. | Đổi thành `var backend: String` để loại bỏ cảnh báo compiler. | **Đã khắc phục** (Build sạch 0 warning ở file sửa) |
| 4 | **Nhãn hiển thị sai `"Cảnh báo sớm 100m [18m]"` khi cùng frame có cả xe gần và xe xa** | Khi frame có 1 xe ở `18m` (vùng `CAUTION`) và 1 xe khác ở `95m` (vùng `HORIZON_100M`), cờ `far_100m_trigger` vẫn bật trong khi `nearest_dist` là `18m`. | Chỉ gắn cờ `far_100m_warning` / `"Cảnh báo sớm 100m"` khi toàn bộ kích hoạt `CAUTION` đều ở tầm xa và `nearest_dist >= 40m` (đồng bộ cả `safety_warning.py`, `YoloOnnxDetector.kt`, `SensorFusionEngine.kt`, `MainActivity.kt`) và thêm regression test cho kịch bản hỗn hợp `18m + 95m`. | **Đã khắc phục** (Regression test Python & Android đều PASS) |

---

## 3. Kết quả kiểm thử cuối cùng (sau lần sửa code cuối)

- **Kiểm thử tự động (`.\run_all_tests.ps1`):**
  - Python (`tests/test_adas_pipeline.py`): **8 / 8 PASS** (ước lượng cự ly 100m, hành lang 4 tầng, lọc đầu xe, sương mù CLAHE, mixed-distance 18m+95m, Phổ 3D BEV 100m, Smart Capture, Sync Server HTTP + chống trùng + xuất dataset).
  - Android JVM Unit Tests (`testDebugUnitTest` & `testReleaseUnitTest` — `SafetyAndFusionTest`): **6 / 6 PASS** trên cả hai biến thể Debug và Release.
- **Đóng gói APK Release (`.\build_all_apks.ps1`):**
  - `AdventureCopilot-arm64-v8a.apk` (31.93 MB) — **BUILD SUCCESSFUL** (`lintVitalRelease` + R8 + ký bằng `adventure-release.jks`).
  - `AdventureCopilot-armeabi-v7a.apk` (26.77 MB) — **BUILD SUCCESSFUL**.
  - `AdventureCopilot-universal-ARM.apk` (44.40 MB) — **BUILD SUCCESSFUL**.
- **PoC trên 6 video thực tế (`src/run_poc.py`):**
  - Đã xử lý toàn bộ 7.194 frames trên 6 video Tây Thiên – Tam Đảo, ghi nhận 105 khoảnh khắc vào `outputs/memory.db` (lưu ý: `outputs/report.md` được xuất ở lượt chạy PoC trước bản vá nhãn hỗn hợp `18m + 95m`; logic sửa đã được kiểm chứng bằng unit test hồi quy sau đó).
- **Lưu ý phạm vi chưa kiểm thử trên thiết bị thật:** Máy tính hiện chưa cắm Redmi Note 12 Pro 4G qua USB (`adb devices` trống), nên kiểm thử chạy thực tế trên phần cứng điện thoại, CameraX, BLE Radar thật và upload qua Wi-Fi LAN cần chạy nghiệm thu trực tiếp khi cài APK lên máy.

---

## 4. Cập nhật Nâng cấp Model Khoảng Cách & `/boost` (`v1.3.0-distance-boost`)

Ngày cập nhật: 28/12/2026

1. **Nâng cấp mô hình chẩn đoán khoảng cách đa tín hiệu (PC + ONNX + Android Parity):**
   - Bổ sung `src/distance_models.py` (`DistanceDiagnosisEngine`, `KalmanDistanceFilter1D`) và đồng bộ thuật toán sang Android (`DistanceEstimator.kt` với `sampleDirectDepthMap` & `DistanceKalmanTracker`, `overrideDistanceMeters` trong `SafetyModels.kt`, `runDepthPass` chế độ `scale_fill = True` trong `YoloOnnxDetector.kt`) với đủ 21 cặp tiền nghiệm kích thước (`REAL_HEIGHT_METERS` / `REAL_WIDTH_METERS`) và giữ nguyên 14 ID `TARGET_CLASSES`.
   - Hiệu chuẩn chuẩn hóa tiêu cự đẳng hướng (`estimate_aspect_focal_norm` tỉ lệ theo $\sqrt{W/H}$ bất biến góc xoay 90°), sửa `obs_wh` theo không gian pixel thay vì tọa độ chuẩn hóa, nâng độ phân giải `yolo26n-depth` lên **`384x384`** (`19.81 MB`, `33.8 ms` ORT CPU) kèm **hiệu chuẩn tỷ lệ EMA trực tuyến** và tăng trọng số depth khi vật cản bị che khuất một phần.
   - Tích hợp `cross_class_nms`, `is_crop_edge_clipped`, kiểm tra sương mù cả vùng chân trời `[0.15h..0.55h]`, đồng bộ lọc ego-mount góc dưới & mũ bảo hiểm, ghép mục tiêu Radar không gian `(angle_deg, dist_m)`, thêm `requestMtu(185)` (`RadarBleClient.kt`), truyền/giải mã `tof_min_m` trong `RADAR_V2` (`esp32_radar_bridge.ino`, `SensorFusionEngine.kt`, `spectral_fusion.py`) và đồng bộ kết quả fusion lên `OverlayView` + `SpectralFusionView`.
   - Kết quả chuẩn tổng hợp 240 mẫu (`src/distance_benchmark.py`, phiên `boost-03-final`): `hybrid_kalman` giảm **MAE `-94.12%`** (`6.502 m -> 0.382 m`), **RMSE `-92.18%`** (`8.183 m -> 0.640 m`), **Jitter MAD `-93.71%`** (`1.144 m -> 0.072 m`), đạt **`100.00%`** mẫu trong `±15%`. Trên 3 video Tam Đảo đối chiếu với `yolo26n-depth.pt` 768px: trùng lặp liên lớp **`0.00%`**, `<=16m MAE` còn **`1.70 m`** (video dọc) và **`2.00 m`** (video sương mù).
2. **Thiết lập và chạy thực tế quy trình `/boost` (`run_boost.ps1` + `src/boost_session.py`):**
   - Phiên 1 (`boost-01-baseline`): phát hiện **`CRITICAL=4`**, **`HIGH=13`**.
   - Phiên 2 (`boost-02-post-upgrade`): **`PASS` (`exit_code = 0`)**.
   - Phiên 3 (`boost-03-final`): **`PASS` (`exit_code = 0`, `CRITICAL=0, HIGH=0, MEDIUM=0, LOW=0`)**, **54/54 lượt kiểm thử kết hợp** (`20/20` Python + `17/17` Android Debug + `17/17` Android Release) và đóng gói lại 3 APK Release trong `apk_cai_dat/` (`51.76 MB`, `46.60 MB`, `64.22 MB`).
3. **Báo cáo chi tiết & nhật ký có thể kiểm tra trực tiếp:**
   - Báo cáo nâng cấp mô hình khoảng cách: [docs/07-bao-cao-nang-cap-model-khoang-cach.md](07-bao-cao-nang-cap-model-khoang-cach.md)
   - Báo cáo phiên `/boost` & sửa chữa lỗi: [docs/08-bao-cao-phien-boost-va-sua-chua.md](08-bao-cao-phien-boost-va-sua-chua.md)
   - Nhật ký JSON/Markdown các phiên `/boost`: `outputs/boost_sessions/boost-01-baseline.*`, `boost-02-post-upgrade.*` và `boost-03-final.*`

