# BÁO CÁO TRẢI NGHIỆM DỰ ÁN: ADVENTURE AI COPILOT
**Môn học:** Phát triển và Bảo trì phần mềm  
**Phiên bản hệ thống báo cáo:** `v1.3.0-distance-boost` (kế thừa từ `v1.2.0-100m-sync`)  
**Ngày lập báo cáo:** 28/12/2026  

---

## Thông tin chung

| Hạng mục | Nội dung thực tế của nhóm |
| :--- | :--- |
| **Tên đề tài / Hệ thống** | **Adventure AI Copilot** — Hệ thống Hỗ trợ An toàn Lái xe máy thông minh (Motorcycle ADAS), Hợp nhất Đa cảm biến (Camera + Radar mmWave + ToF) và Bộ nhớ Hành trình AI Second Brain |
| **Sinh viên thực hiện** | **`[Họ tên của bạn]` — MSSV: `[Mã SV của bạn]` (Thực hiện độc lập 1 người)**<br>- Trực tiếp thiết kế, lập trình toàn bộ 3 phân hệ (PC Python `src/`, Android Kotlin `android-app/`, ESP32 `firmware/`), xây dựng Sync Server (`:8765`), mang thiết bị chạy thử nghiệm thực địa & thu thập dữ liệu đánh giá.<br>- Tài khoản GitHub commit: `autungdz-debug <autungdz@gmail.com>`. |
| **Tài nguyên dự án** | - **GitHub Repository:** https://github.com/autungdz-debug/adventure-ai-copilot.git <br>- **Nhánh mới nhất:** `feat/v1.3.0-distance-boost` (commits `15f6ede`, `285d056`, `8569cc8`, `6625aa4` từ `main` `1172412`)<br>- **Bản cài đặt APK Release thực tế (`apk_cai_dat/`):** `AdventureCopilot-arm64-v8a.apk` (51.76 MB), `AdventureCopilot-armeabi-v7a.apk` (46.60 MB), `AdventureCopilot-universal-ARM.apk` (64.22 MB)<br>- **Kết quả chạy thực tế trên PC:** `outputs/videos/*_analyzed.mp4`, `outputs/spectral/*_spectral.mp4`, `outputs/memory.db`, Web Dashboard cục bộ `http://127.0.0.1:8765`<br>- **Quản lý công việc / Tiến độ:** `[Chèn link Trello / Jira / GitHub Projects]` *(Nhật ký kỹ thuật & kiểm toán lưu trực tiếp tại `docs/04`, `docs/06`, `docs/07`, `docs/08` và `outputs/boost_sessions/`)* |

---

## 1. Phân tích và Thiết kế

### 1.1. Mô tả bài toán
Tại Việt Nam, người điều khiển xe máy trên các tuyến đường hỗn hợp và đường đèo dốc sương mù dày (như cung đường Tây Thiên – Tam Đảo) thường đối mặt với xe phanh gấp, người đi bộ băng ngang trong tầm nhìn dưới 10–15 m, cua khuất và mất tập trung khi quay đầu. Các hệ thống ADAS thương mại hiện nay chủ yếu phục vụ ô tô giá cao, phụ thuộc kết nối Internet hoặc không phù hợp với đặc thù rung lắc và tương tác không nhìn màn hình trên xe máy. Dự án **Adventure AI Copilot** giải quyết bài toán hỗ trợ an toàn lái xe máy **100% ngoại tuyến (On-Device AI)** trên điện thoại Android tầm trung (tham chiếu **Redmi Note 12 Pro 4G**) và bộ công cụ huấn luyện/mô phỏng trên PC. Hệ thống kết hợp nhận diện vật cản tầm xa tới 100 m bằng thị giác máy tính, đo khoảng cách đa tín hiệu, khử sương mù, hợp nhất cảm biến Radar mmWave/ToF qua Bluetooth BLE, cảnh báo giọng nói tiếng Việt qua tai nghe Bluetooth và tự động lưu/đồng bộ khoảnh khắc hành trình (**AI Second Brain**) phục vụ truy hồi và tái huấn luyện mô hình.

### 1.2. Danh sách chức năng chính (đã xây dựng thực tế)
1. **Nhận diện vật cản & Cảnh báo hành lang 4 tầng tầm xa 100 m** (`src/safety_warning.py`, `YoloOnnxDetector.kt`, `SafetyModels.kt`):
   - Nhận diện 14 lớp giao thông chính qua `YOLOv8n` (`320×320`) (và mở rộng 18–21 nhãn với Open-Vocab `yolov8s-worldv2.pt` trên PC).
   - Quét vùng hành lang hình thang 4 tầng (`DANGER`, `CAUTION`, `FAR`, `HORIZON_100M`), kết hợp Pass 3 Telephoto Crop (`[0.24..0.76] × [0.18..0.48]`) phát hiện xe tầm xa tới 100 m, theo dõi tốc độ nở khung hình (`looming_rate`) và lọc nhiễu đầu xe/gương/mũ bảo hiểm (`is_ego_mount_box`).
2. **Chẩn đoán khoảng cách đa tín hiệu & Lọc Kalman 1D** (`src/distance_models.py`, `DistanceEstimator.kt`):
   - Chuẩn hóa tiêu cự đẳng hướng bất biến góc xoay ngang/dọc ($f_{\text{base}}\sqrt{W/H}$), fallback theo bề rộng khi bị che khuất mép khung hình, chiếu mặt phẳng đường ($h_{\text{cam}} = 1.25\,\text{m}$), lấy mẫu bản đồ độ sâu trực tiếp `yolo26n-depth` (`384×384`, hiệu chuẩn tỷ lệ EMA trực tuyến) hoặc `MiDaS_small` (2-point RANSAC), và làm mượt trạng thái $[d, v_{\text{rel}}]$ qua bộ lọc Kalman kèm `Innovation Gating`.
   - Khử trùng lặp liên lớp (`cross_class_nms`) cho các cặp nhãn đồng nghĩa hoặc chồng lấn (`car`/`truck`/`bus`, `person`/`motorcycle`).
3. **Khử sương mù & Phát hiện mất tập trung** (`src/safety_warning.py`, `MotionInattentionMonitor.kt`):
   - Đo chỉ số sương mù cả dải chân trời `[0.15h..0.55h]` và áp dụng cân bằng tương phản cục bộ **CLAHE** trước khi suy luận.
   - Phát hiện quay đầu mất tập trung bằng Optical Flow (trên PC) và cảm biến Gyroscope (trên Android).
4. **Hợp nhất Đa cảm biến (Sensor Fusion) & Bản đồ Phổ 3D BEV** (`firmware/esp32_radar_bridge/esp32_radar_bridge.ino`, `src/spectral_fusion.py`, `RadarBleClient.kt`, `SensorFusionEngine.kt`, `SpectralFusionView.kt`):
   - Thu nhận dữ liệu Radar `HLK-LD2450` (UART2) và ToF `VL53L5CX` (I2C) qua ESP32 BLE chuẩn `RADAR_V2` (có `tof_min_m` và checksum CRC8 XOR, BLE MTU 185).
   - Hợp nhất mục tiêu Radar – Camera theo tọa độ không gian `(angle_deg, dist_m)`, tính thời gian va chạm động (`TTC`), lọc nhiễu đứng yên theo tốc độ GPS (`GpsSpeedMonitor.kt`), kèm bộ giả lập kịch bản Radar (`RadarScenarioSimulator.kt`) và màn hình Phổ 3D BEV 10–100 m + Camera PiP.
5. **AI Second Brain, Sync Server LAN & Cập nhật Model OTA (`src/smart_capture.py`, `src/recall_cli.py`, `MemoryDbHelper.kt`, `FieldTelemetryLogger.kt`, `ServerSyncClient.kt`, `src/sync_server.py`):**
   - Tự động lưu sự kiện vào SQLite kèm ảnh JPEG, tọa độ GPS và JSON detections.
   - Cho phép tìm kiếm từ khóa tiếng Việt, đánh dấu `Duyệt ĐẠT` / `Báo giả` / cờ thực địa (`TP`, `FP`, `LATE`), đồng bộ HTTP về Web Dashboard PC (`:8765`) và xuất mẫu đã duyệt sang `datasets/external_samples/` để tự động chuẩn bị tập dữ liệu (`prepare_dataset.py`), fine-tune (`train_yolo.py`) và xuất ONNX (`export_mobile.py`).
   - **Phân phối & nạp nóng Model OTA qua Wi-Fi LAN (`GET /api/models`, `GET /models/<name>`):** Sau khi retrain trên PC, app Android chỉ cần bấm `Cập nhật Model OTA` để tải các file `.onnx` mới về `filesDir/ota_models/`, kiểm tra SHA-256 và nạp nóng ngay vào `YoloOnnxDetector` mà không phải build/cài lại APK (có nút `Model gốc` để khôi phục an toàn).
6. **Chế độ vận hành chuyên dụng trên xe máy** (`MainActivity.kt`, `ExternalCameraHelper.kt`, `CopilotForegroundService.kt`, `BootReceiver.kt`, `VoiceAlertManager.kt`):
   - Hỗ trợ CameraX, Camera ngoài USB UVC (`Camera2 External`), test video `.mp4`, cảnh báo còi bíp + giọng nói TTS tiếng Việt, dịch vụ chạy nền Foreground Service và chế độ Cam độc lập tự khởi động khi cấp nguồn (`BootReceiver`).

### 1.3. Kiến trúc & Công nghệ sử dụng

| Tầng / Phân hệ | Công nghệ & Phiên bản thực tế | Vai trò trong dự án | Lý do lựa chọn |
| :--- | :--- | :--- | :--- |
| **Frontend Mobile (Android)** | Kotlin (JVM 17), Android SDK (`minSdk 26`, `targetSdk 34`), Material 3, ViewBinding, CameraX `1.3.4`, Coroutines `1.8.1`, Custom Canvas (`OverlayView`, `SpectralFusionView`), Android TTS & BLE GATT | Ứng dụng chạy trực tiếp trên điện thoại gắn xe máy (`com.adventure.copilot`) | Truy cập phần cứng camera (gồm USB UVC), cảm biến Gyro/GPS, Bluetooth BLE và chạy Foreground Service ổn định hơn giải pháp đa nền tảng. |
| **AI Edge Inference** | `ONNX Runtime Android 1.19.2`, `onnxruntime 1.32.0`, `PyTorch 2.15.0+cpu`, `Ultralytics 8.4.220`, `OpenCV 5.1.0`, `NumPy 2.4.6` (Python `3.11.9`) | Suy luận `adventure_yolov8n.onnx` (`12.14 MB`, `320×320`) và `yolo26n_depth.onnx` (`19.81 MB`, `384×384`), khử sương CLAHE | Mô hình gọn nhẹ, chạy 100% offline không cần mạng 4G/5G và giữ đồng nhất công thức giữa PC và Android. |
| **Backend Sync & Nghiệm thu** | Python `ThreadingHTTPServer` (`src/sync_server.py`), HTML/CSS/Vanilla JS + HTML5 `<canvas>` | Máy chủ HTTP cổng `8765` nhận dữ liệu từ Android qua LAN, hiển thị Dashboard nghiệm thu và xuất dataset YOLO | Nhẹ, không cần cài web framework/CSDL rời, người dùng chỉ cần chạy 1 file `run_sync_server.bat`. |
| **Cơ sở dữ liệu (Database)** | `SQLite 3.45.1` (PC `outputs/memory.db`, `server_data/server_memories.db`) và Android `SQLiteOpenHelper` (`adventure_memories.db` v2, `field_telemetry.db` v1) + `memory_index.json` | Lưu chỉ mục ký ức hành trình, telemetry GPS/TTC thực địa và trạng thái nghiệm thu | Nhúng sẵn trên cả Python và Android, truy vấn tức thì khi mất mạng, dễ sao lưu thành 1 file `.db`. |
| **Phần cứng & Firmware** | Arduino C++ cho `ESP32`, Radar `HLK-LD2450` (UART2 `256000 baud`), ToF `VL53L5CX` (I2C), BLE Nordic UART Service | Đọc mục tiêu Radar/ToF và phát gói `RADAR_V2` sang điện thoại ở tần số `10–20 Hz` | Chi phí linh kiện thấp (~450k–850k VNĐ), Radar 24 GHz hoạt động xuyên sương mù tốt hơn LiDAR giá rẻ. |

### 1.4. Thiết kế thực tế của dự án

#### a) Sơ đồ Use Case & Luồng nghiệp vụ chính
```mermaid
flowchart LR
    Rider["Người lái xe máy<br/>(Android App)"]
    Engineer["Người vận hành / Kỹ sư<br/>(PC Workstation)"]

    subgraph Mobile["Ứng dụng Android (100% Offline)"]
        UC1["(1) Giám sát hành lang ADAS 100m<br/>& Khử sương CLAHE"]
        UC2["(2) Kết nối Radar/ToF BLE<br/>& Xem Phổ 3D BEV"]
        UC3["(3) Cảnh báo còi bíp / Giọng nói TTS<br/>& Chống mất tập trung"]
        UC4["(4) Tự động chụp & Truy hồi<br/>AI Second Brain (SQLite)"]
        UC5["(5) Gắn nhãn TP/FP/LATE<br/>& Đồng bộ qua Wi-Fi LAN"]
    end

    subgraph PC["Hệ thống PC & Sync Server (:8765)"]
        UC6["(6) Phân tích PoC video & Benchmark<br/>(/boost & distance_benchmark)"]
        UC7["(7) Duyệt nghiệm thu Web Dashboard<br/>& Xuất mẫu external_samples"]
        UC8["(8) Chuẩn bị dữ liệu, Fine-tune YOLO<br/>& Xuất ONNX sang Android"]
    end

    Rider --> UC1
    Rider --> UC2
    Rider --> UC3
    Rider --> UC4
    Rider --> UC5
    UC5 -- "HTTP POST /api/memories<br/>& /api/field-trips/events" --> UC7
    Engineer --> UC6
    Engineer --> UC7
    UC7 --> UC8
    UC8 -- "yolov8n.onnx &<br/>yolo26n_depth.onnx" --> UC1
```

#### b) Sơ đồ Cơ sở dữ liệu (ERD) trích từ mã nguồn thực tế
Các bảng dưới đây được trích nguyên trạng từ `src/smart_capture.py`, `src/sync_server.py`, `MemoryDbHelper.kt` và `FieldTelemetryLogger.kt`:

```mermaid
erDiagram
    PC_MEMORIES {
        INTEGER id PK
        TEXT video_name
        REAL timestamp_sec
        TEXT event_type
        TEXT risk_level
        REAL fog_score
        TEXT objects_csv
        TEXT tags_csv
        TEXT summary_vi
        TEXT image_path
    }

    ANDROID_MEMORIES {
        INTEGER id PK
        INTEGER timestamp_ms
        TEXT source_label
        TEXT event_type
        TEXT risk_level
        REAL fog_score
        TEXT objects_csv
        TEXT tags_csv
        TEXT summary_vi
        TEXT image_path
        TEXT gps_label
        TEXT acceptance_status
        TEXT sync_status
        TEXT device_model
        INTEGER server_id FK
        TEXT detections_json
    }

    SYNCED_MEMORIES {
        INTEGER id PK
        INTEGER client_memory_id "UK(device_model, client_memory_id)"
        TEXT device_model
        TEXT app_version
        INTEGER timestamp_ms
        TEXT source_label
        TEXT event_type
        TEXT risk_level
        REAL fog_score
        TEXT objects_csv
        TEXT tags_csv
        TEXT summary_vi
        TEXT gps_label
        TEXT acceptance_status
        TEXT detections_json
        TEXT image_filename
        TEXT received_at
    }

    ANDROID_FIELD_EVENTS {
        INTEGER id PK
        TEXT session_id
        INTEGER timestamp_ms
        REAL latitude
        REAL longitude
        INTEGER speed_kmh
        TEXT risk_level
        REAL nearest_meters
        REAL ttc_seconds
        REAL fog_score
        INTEGER inference_ms
        TEXT objects_csv
        TEXT radar_source
        TEXT user_label
        TEXT sync_status
    }

    SERVER_FIELD_EVENTS {
        INTEGER id PK
        TEXT device_model "UK(device_model, session_id, client_event_id)"
        TEXT app_version
        INTEGER client_event_id
        TEXT session_id
        INTEGER timestamp_ms
        REAL latitude
        REAL longitude
        INTEGER speed_kmh
        TEXT risk_level
        REAL nearest_meters
        REAL ttc_seconds
        REAL fog_score
        INTEGER inference_ms
        TEXT objects_csv
        TEXT radar_source
        TEXT user_label
        TEXT received_at
    }

    ANDROID_MEMORIES ||--o| SYNCED_MEMORIES : "POST /api/memories -> server_id"
    ANDROID_FIELD_EVENTS ||--o| SERVER_FIELD_EVENTS : "POST /api/field-trips/events"
```

#### c) Giao diện mẫu của 3 màn hình cốt lõi (trích từ layout & mã nguồn thực tế)
*(Lưu ý: Trong repository không lưu file ảnh `.fig`/Wireframe rời; thiết kế giao diện được hiện thực hóa trực tiếp bằng XML Layout và HTML Template dưới đây — nhóm có thể chụp bổ sung ảnh Figma hoặc ảnh chụp trực tiếp khi gắn vào bản Word/PDF nộp cuối)*:
1. **Màn hình Lái xe Fusion (`android-app/app/src/main/res/layout/activity_main.xml` — `#driveContainer`):**
   - Thanh chuyển tab trên cùng (`Lái xe Fusion` / `Second Brain (N)`).
   - Khung trung tâm hiển thị `SpectralFusionView` (lớp nền Phổ 3D BEV 10–100 m) và `cameraStage` (`PreviewView` CameraX / `videoFrameView` MP4 + `OverlayView` vẽ hành lang 4 tầng và bounding box). Ở chế độ Phổ 3D, `cameraStage` tự thu nhỏ thành **PiP góc phải trên**.
   - Thẻ HUD phía trên (`#hudCard`) hiển thị banner rủi ro (`tvRiskBanner`), thông số (`FPS`, `Sương mù`, `Radar`), nút `Thu gọn`; dải nút điều khiển dưới đáy gồm `Tạm dừng AI`, `Phổ 3D`, `Chụp ký ức`, cùng thanh cuộn chọn `Mode`, `Radar BLE`, `Mô phỏng`, `Cờ Báo giả`, `Cờ Bỏ lọt`, `Âm`, `Test MP4`, `Camera`, `Cam ngoài`, `Độc lập`.
2. **Màn hình AI Second Brain & Đồng bộ (`#recallContainer` + `item_memory.xml`):**
   - Ô tìm kiếm từ khóa tiếng Việt (`etSearchRecall`), thanh cấu hình URL Sync Server (`http://192.168.1.100:8765`, nút `Test`, nút `Đồng bộ (N)`), và `RecyclerView` danh sách thẻ ký ức (ảnh thumbnail `96×96dp`, badge loại sự kiện, tóm tắt tiếng Việt, GPS, trạng thái nghiệm thu và 2 nút `Duyệt ĐẠT` / `Báo giả`).
3. **Web Dashboard Nghiệm thu trên PC (`render_dashboard_html` trong `src/sync_server.py`):**
   - Giao diện web nền tối hiển thị thống kê tổng quan (`Precision %`, `Recall proxy %`), bản đồ Canvas lộ trình GPS tô màu theo mức rủi ro, bảng sự kiện thực địa `TP/FP/LATE` (hỗ trợ xuất CSV), danh sách ký ức kèm nút duyệt trực tiếp và nút `Xuất dataset tái huấn luyện`.

---

## 2. Phát triển hệ thống

### 2.1. Phân chia công việc theo phân hệ (Thực hiện cá nhân)

Dự án được thực hiện độc lập bởi 01 sinh viên từ khâu phân tích, lập trình đa nền tảng đến mang thiết bị chạy thử nghiệm thực địa và thu thập dữ liệu:

| Người thực hiện | Phân hệ / Module phụ trách | Tệp mã nguồn chính | Tiến độ / Trạng thái |
| :--- | :--- | :--- | :--- |
| `[Họ tên của bạn]` *(Solo)* | Phân hệ 1 — Lõi ADAS PC, chẩn đoán khoảng cách đa tín hiệu, Kalman, chuẩn bị dữ liệu & huấn luyện YOLO/ONNX | `src/safety_warning.py`, `src/distance_models.py`, `src/ai_verifiers.py`, `src/prepare_dataset.py`, `src/train_yolo.py`, `src/export_mobile.py`, `src/distance_benchmark.py` | Hoàn thành 100% (`v1.3.0-distance-boost`) |
| `[Họ tên của bạn]` *(Solo)* | Phân hệ 2 — Ứng dụng Android Kotlin: CameraX/UVC, chạy `yolov8n.onnx` & `yolo26n_depth.onnx`, Overlay, Phổ 3D BEV, Audio TTS, SQLite & UI | `MainActivity.kt`, `YoloOnnxDetector.kt`, `DistanceEstimator.kt`, `SafetyModels.kt`, `OverlayView.kt`, `SpectralFusionView.kt`, `MemoryDbHelper.kt`, `VoiceAlertManager.kt`, `ExternalCameraHelper.kt` | Hoàn thành code & build 3 APK Release; chờ đồng bộ log thực địa |
| `[Họ tên của bạn]` *(Solo)* | Phân hệ 3 — Firmware ESP32 BLE Radar/ToF, Sensor Fusion, Sync Server LAN Dashboard, bộ kiểm thử tự động & `/boost` | `firmware/esp32_radar_bridge/esp32_radar_bridge.ino`, `RadarBleClient.kt`, `SensorFusionEngine.kt`, `src/spectral_fusion.py`, `src/sync_server.py`, `src/boost_session.py`, `tests/test_adas_pipeline.py`, `SafetyAndFusionTest.kt` | Hoàn thành 100% (54/54 test + `/boost` PASS) |

*(Ghi chú: Nhóm đính kèm ảnh chụp bảng quản lý tiến độ Trello/Jira/GitHub Projects tại đây khi xuất bản báo cáo cuối).*

### 2.2. Quy trình làm việc với mã nguồn
- **Tổ chức thư mục mã nguồn:**
  - `src/`: toàn bộ pipeline Python trên PC (xử lý video, ADAS, khoảng cách, phổ 3D, Smart Capture, Sync Server, benchmark và `/boost` audit).
  - `android-app/`: dự án Gradle Kotlin (`com.adventure.copilot`) chia theo package `ai/`, `audio/`, `camera/`, `memory/`, `sensor/`, `sensors/`, `service/`, `sync/`, `ui/`.
  - `firmware/esp32_radar_bridge/`: mã nguồn nhúng `.ino` cho ESP32.
  - `models/`: chứa model gốc, teacher (`yolov8m.pt`, `yoloe-11s-seg.pt`), bản fine-tune (`adventure_yolov8n.pt`) và bản xuất ONNX (`adventure_yolov8n.onnx`, `yolo26n_depth.onnx`).
  - `datasets/`, `outputs/`, `apk_cai_dat/`, `tests/`, `docs/`: dữ liệu mẫu, kết quả PoC/benchmark, APK đầu ra, unit tests và tài liệu kỹ thuật.
- **Quy ước Git & Thực trạng nhánh hiện tại:**
  - Nhánh gốc `main` lưu phiên bản `v1.2.0-100m-sync` (commit `1172412` ngày `16/12/2026`). Toàn bộ bản nâng cấp `v1.3.0-distance-boost` và tính năng OTA Model LAN đã được tách sang nhánh mới `feat/v1.3.0-distance-boost` và đẩy lên `origin` (https://github.com/autungdz-debug/adventure-ai-copilot/pull/new/feat/v1.3.0-distance-boost) gồm các commit sạch: `15f6ede`, `285d056`, `8569cc8`, `6625aa4`. Quy ước đề xuất cho các vòng phát triển tiếp theo là tách nhánh `feat/<tên-tính-năng>` và `fix/<mã-lỗi>` từ `main`, chỉ merge sau khi `.\run_all_tests.ps1` và `.\run_boost.ps1` đạt `exit_code = 0`.
  - *(Chèn ảnh chụp lịch sử Commit / Git Graph / Pull Request từ GitHub tại đây).*

### 2.3. Nguồn dữ liệu video thực tế & Sản phẩm hoàn thiện

Hệ thống sử dụng nguồn dữ liệu video hành trình thực tế quay trên cung đường Tây Thiên – Tam Đảo (tổng 7 tệp `.mp4` gốc gồm **6 video duy nhất** + 1 tệp trùng SHA-256 tự động lọc bỏ bởi `src/video_utils.py`, tổng cộng **7.194 khung hình / 240,0 giây**), xuất ra 6 video HUD phân tích (`outputs/videos/*_analyzed.mp4`, `458,38 MB`), 6 video Phổ 3D BEV (`outputs/spectral/*_spectral.mp4`, `171,59 MB`), **223 ảnh** trong `outputs/captures/` (gồm cả 5 ảnh `Webcam_PC`) và **105 bản ghi** trong `outputs/memory.db`:

| Mã | Nguồn video đầu vào (Tệp gốc) | Thông số kỹ thuật | Kịch bản giao thông thực tế | Đầu ra đã sinh (`outputs/`) |
| :--- | :--- | :--- | :--- | :--- |
| **V1** | `1795749985973_280893360134707748_6805271962643469232.mp4` | `1280×720` @ `30.00 fps` (`203 fr`, `6.8s`, `2.57 MB`) | Đường bằng tiếp cận giao lộ, gờ giảm tốc, xe máy & ô tô phía trước | `..._analyzed.mp4` (`18.01 MB`), `..._spectral.mp4` (`19.09 MB`), 11 ảnh |
| **V2** | `1795749986120_280893360134707748_6805271962643469232 (1).mp4` *(bản trùng SHA-256 bỏ qua)* | `720×1280` @ `29.99 fps` (`452 fr`, `15.1s`, `5.26 MB`) | Leo dốc đèo gần Villa Phương Nam, quay đầu ngắm cảnh (`126 fr`) | `..._analyzed.mp4` (`39.01 MB`), `..._spectral.mp4` (`20.78 MB`), 21 ảnh |
| **V3** | `1795749986287_280893360134707748_6805271962643469232.mp4` | `720×1280` @ `30.00 fps` (`626 fr`, `20.9s`, `7.13 MB`) | Đỉnh Tam Đảo sương mù dày (`<15m`), bật CLAHE (`46 fr`), ô tô & người đi bộ | `..._analyzed.mp4` (`30.87 MB`), `..._spectral.mp4` (`28.16 MB`), 27 ảnh |
| **V4** | `New folder/1795856273230_280893360134707748_6805271962643469232.mp4` | `720×1280` @ `29.99 fps` (`1.740 fr`, `58.0s`, `19.12 MB`) | Đường hỗn hợp đông xe, đoạn thi công, xe tải & tay lái/gương | `..._analyzed.mp4` (`123.85 MB`), `..._spectral.mp4` (`40.14 MB`), 63 ảnh |
| **V5** | `New folder/1795856273376_280893360134707748_6805271962643469232.mp4` | `720×1280` @ `29.98 fps` (`2.471 fr`, `82.4s`, `27.01 MB`) | Hành trình đèo dài có xe buýt, xe tải, xe máy, xe đạp mật độ cao | `..._analyzed.mp4` (`154.72 MB`), `..._spectral.mp4` (`25.66 MB`), 64 ảnh |
| **V6** | `New folder/1795856273620_280893360134707748_6805271962643469232.mp4` | `720×1280` @ `29.99 fps` (`1.702 fr`, `56.8s`, `18.70 MB`) | Đoạn dốc nhiều xe máy, xe đạp, người đi bộ & vật cản ven đường | `..._analyzed.mp4` (`91.91 MB`), `..._spectral.mp4` (`37.76 MB`), 32 ảnh |

**Các ảnh minh họa thực tế tiêu biểu đã kiểm tra trực tiếp:**
1. **ADAS HUD 4 tầng ban ngày (V1):** `outputs/captures/1795749985973_2808933601/blackbox_incident_t00.17s.jpg` (`RISK: DANGER | near=16m`, phát hiện `person 0.73 16m`, `car 0.44 34m`, lọc mũ bảo hiểm đáy khung).
2. **ADAS trong sương mù Tam Đảo (V3):** `outputs/captures/1795749986287_2808933601/blackbox_incident_t12.27s.jpg` (`fog=0.09`, bắt `car 0.82 13m [DANGER]` & `car 0.87 16m [CAUTION]`).
3. **Đường đông + công trường + lọc tay lái/gương chiếu hậu (V4):** `outputs/captures/1795856273230_2808933601/blackbox_incident_t00.00s.jpg` (`RISK: DANGER | near=10m`, bắt `car 10m`, công nhân áo cam `person 0.43 23m`, loại bỏ hoàn toàn gương/tay lái).
4. **Cảnh báo mất tập trung & Auto-Vlog phong cảnh (V2):** `outputs/captures/1795749986120_2808933601/inattention_alert_t13.84s.jpg` (`CANH BAO MAT TAP TRUNG`, `Pan dx: -5.99`) và `scenic_moment_t10.04s.jpg` (ảnh phong cảnh thung lũng Tam Đảo sạch không HUD).
5. **Chế độ Phổ 3D BEV + Camera PiP (V1 & V4):** `outputs/spectral/1795749985973_2808933601_spectral.mp4` (`#1 motorcy 18.8m`, `#2 car 20.1m` + Spectral Depth Map) và `outputs/spectral/1795856273230_2808933601_spectral.mp4` (`RISK: CAUTION | Nearest: 16.0m`, `#1 car 16.0m`, `#2 car 18.5m`, `#3 car 18.6m`).
6. **Ứng dụng Android & Sync Server LAN (`apk_cai_dat/` + `src/sync_server.py`):** 3 file APK Release đã ký sẵn (`51.76 MB`, `46.60 MB`, `64.22 MB`) tích hợp OTA Model LAN; Web Dashboard tại `http://127.0.0.1:8765`.
   - *(Lưu ý thực tế: Do PC hiện chưa kết nối thiết bị Redmi Note 12 Pro 4G qua USB, nhóm cần cài APK và chụp bổ sung 2–3 ảnh màn hình app đang chạy trên điện thoại thật để đính kèm vào mục này).*

---

## 3. Kiểm thử (Test)

### 3.1. Danh sách Test Case thực tế
Toàn bộ các Test Case dưới đây được trích từ bộ kiểm thử tự động `tests/test_adas_pipeline.py`, `android-app/app/src/test/java/com/adventure/copilot/SafetyAndFusionTest.kt` và `src/distance_benchmark.py` (đã thực thi lại trực tiếp trong phiên báo cáo ngày `28/12/2026`).

| Mã TC | Chức năng | Dữ liệu thử | Kết quả mong đợi | Kết quả thực tế | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TC-01** | Ước lượng khoảng cách tầm xa 100m (`estimate_distance_meters`) | Box `car` chiều cao chuẩn hóa nhỏ (tương ứng cự ly 80–110 m) | Trả về khoảng cách mét hợp lệ trong dải `<= 130 m`, không bị kẹp mất tín hiệu xa | Khớp dải 100 m theo `test_distance_estimation_100m_range` | **Pass** |
| **TC-02** | Phân vùng hành lang 4 tầng (`SafetyAnalyzer`) | Box ở các tọa độ thuộc `DANGER`, `CAUTION`, `FAR`, `HORIZON_100M` | Phân loại đúng mức rủi ro tương ứng với từng đa giác hành lang | Phân loại chính xác 4 tầng (`test_four_tier_corridors`) | **Pass** |
| **TC-03** | Sửa nhãn hỗn hợp cự ly (`18m + 95m`) | 1 frame có đồng thời 1 xe ở `18m` (`CAUTION`) và 1 xe ở `95m` (`HORIZON_100M`) | `nearest_distance_m ~ 18m`, cờ `far_100m_warning = False` (không gán nhầm nhãn 100m) | `far_100m_warning == False` ở cả Python và Android | **Pass** |
| **TC-04** | Khử nhiễu đầu xe/gương (`is_ego_mount_box`) | Box lớn chiếm mép đáy khung hình (`y2 >= 0.98`, diện tích đáy) hoặc vùng mũ bảo hiểm | Box bị loại khỏi danh sách vật cản cảnh báo | Loại bỏ chính xác trên cả Python và Android (`testEgoMountSuppression`) | **Pass** |
| **TC-05** | Đo sương mù & Khử sương CLAHE | Ảnh độ tương phản thấp / sương mù dải chân trời `[0.15h..0.55h]` | `fog_score` vượt ngưỡng, cờ `is_foggy = True`, ảnh sau CLAHE tăng độ tương phản | Hoạt động đúng (`test_fog_score_and_dehaze`, `test_depth_ema_scale_horizon_fog_ego_helmet_and_tof`) | **Pass** |
| **TC-06** | Đa tín hiệu khoảng cách & Lọc Kalman 1D | 240 mẫu tổng hợp có Ground Truth 3D (gồm khung dọc `720×1280` & che khuất mép) + chuỗi nhiễu gai 1 frame | `hybrid_kalman` giảm MAE/RMSE `>= 40%`, Jitter `>= 35%`, gating không bị kéo vọt bởi 1 frame nhiễu | MAE giảm **94.12%** (`6.502m -> 0.382m`), RMSE giảm **92.18%**, `100.00%` trong `±15%` | **Pass** |
| **TC-07** | Tương thích PyTorch vs ONNX `yolo26n-depth` (`scale_fill = True`) | Khung ảnh thật đưa qua `yolo26n-depth.pt` và `yolo26n_depth.onnx` với stretch-resize `384×384` | Sai lệch đầu ra giữa PyTorch và ONNX nhỏ (`MAE < 0.1 m`), tương quan tuyến tính `r > 0.999` | Khớp gần tuyệt đối (`MAE = 0.013 m`, `r = 0.99999` khi `scale_fill = True`) | **Pass** |
| **TC-08** | Cross-Class & Synonym NMS | 2 box chồng lấn cao giữa `car` và `truck` (hoặc `stop sign` và `traffic sign`) | Giữ 1 box điểm tin cậy cao hơn, triệt tiêu box trùng liên lớp | Trùng lặp liên lớp trên 3 video Tam Đảo giảm từ `8.97%` xuống **`0.00%`** | **Pass** |
| **TC-09** | Giải mã `RADAR_V2` + `tof_min_m` & TTC động (Android) | Chuỗi `RADAR_V2:<ts>:<tof_min_m>:<crc8>\|...` hợp lệ và sai checksum CRC8 | Gói đúng CRC được parse kèm mục tiêu ToF; gói sai CRC bị loại bỏ; `TTC` tính đúng theo tốc độ tương đối | Tất cả assertion trong `testRadarV2ChecksumAndSpatialMatching` & `testRadarV2TofPropagation...` đạt | **Pass** |
| **TC-10** | Đồng bộ HTTP Sync Server & Xuất dataset | `SmartMemoryStore` ghi `memory.db` -> `POST /api/memories` (gửi lặp 2 lần cùng `client_memory_id`) -> duyệt `ACCEPTED` -> `POST /api/export-dataset` | Chống trùng bản ghi, cập nhật trạng thái và xuất file ảnh/nhãn sang `external_samples` | Hoàn thành chu trình không lỗi khóa file SQLite (`test_smart_capture_and_sync_server_roundtrip`) | **Pass** |
| **TC-11** | Đồng bộ bảng lớp & tiền nghiệm Python ↔ Android | Đối chiếu `TARGET_CLASSES`, `REAL_HEIGHT_METERS`, `REAL_WIDTH_METERS` | Khớp chính xác **14 ID** detector và **21 nhãn** kích thước vật lý giữa 2 nền tảng | Khớp 100% ở cả `test_boost_static_audit_clean` và `testClassAndPriorsParityWithPython` | **Pass** |
| **TC-12** | Cập nhật & nạp nóng Model OTA qua LAN | `GET /api/models`, `/models/yolov8n.onnx`, thử path traversal `../secrets.txt` & kiểm tra SHA-256 trên Android | Trả manifest SHA-256 chuẩn, tải đúng byte, chặn traversal 404, resolve & clear OTA trong `filesDir` | Đạt 100% ở `test_sync_server_ota_models_manifest_and_download` & `testOtaModelManifestParsingSha256AndStorageResolution` | **Pass** |

### 3.2. Nhật ký lỗi (Bug Log) thực tế

| Mã Bug | Mô tả lỗi | Bằng chứng / Log lỗi | Nguyên nhân gốc rễ | Cách đã sửa | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **BUG-01** | Lỗi `PermissionError: [WinError 32]` khóa file `memory.db` khi test dọn thư mục trên Windows | Traceback khi tearDown unit test và audit AST ở `src/recall_cli.py:15` | Dùng `with sqlite3.connect(...) as conn:` trong Python chỉ commit/rollback transaction chứ **không đóng connection**, giữ lock file trên Windows | Chuyển toàn bộ sang `with contextlib.closing(sqlite3.connect(...)) as conn:` ở `smart_capture.py`, `sync_server.py`, `recall_cli.py` + kiểm toán AST tự động | **Đã sửa** |
| **BUG-02** | `ClassNotFoundException: com.adventure.copilot.SafetyAndFusionTest` khi chạy Gradle Unit Test | Lỗi Gradle `Test Executor` trên Windows Java 17 khi chạy từ thư mục `D:\Hệ thống hỗ trợ lái xe` | Tiến trình con đọc `@argfile` classpath theo mã ANSI (CP1252) làm tên đường dẫn tiếng Việt bị biến thành `D:\H? th?ng...` | Thêm `-Dfile.encoding=UTF-8` trong `testOptions` (`build.gradle.kts`) và dùng `subst` ánh xạ ổ đĩa ASCII tạm trong `run_all_tests.ps1` và `build_all_apks.ps1` | **Đã sửa** |
| **BUG-03** | Hiển thị sai nhãn `"Cảnh báo sớm 100m [18m]"` khi cùng frame có xe gần và xe xa | Phát hiện khi kiểm thử frame có cả xe `18m` (`CAUTION`) và xe `95m` (`HORIZON_100M`) | Cờ `far_100m_trigger` bật độc lập theo vùng `HORIZON_100M` mà không kiểm tra `nearest_dist >= 40m` | Chỉ bật `far_100m_warning` khi mọi kích hoạt `CAUTION` đều ở tầm xa và `nearest_dist >= 40m` (đồng bộ cả Python & Kotlin) | **Đã sửa** |
| **BUG-04** | Sai lệch **`MAE = 7.128 m`** trên `yolo26n_depth.onnx` Android so với PyTorch PC | Đối chiếu thực nghiệm Gate-2 giữa `yolo26n-depth.pt` và `YoloOnnxDetector.kt` | Android tiền xử lý ảnh bằng letterbox chèn viền xám `114`, trong khi Ultralytics `DepthPredictor` dùng `scale_fill = True` (stretch-resize toàn khung) | Đổi `YoloOnnxDetector.kt:runDepthPass` sang stretch-resize trực tiếp và lấy mẫu qua `DistanceEstimator.sampleDirectDepthMap(...)`, đưa `MAE` còn **`0.013 m`** | **Đã sửa** |
| **BUG-05** | Trùng lặp liên lớp **`8.97%`** và thổi phồng khoảng cách khung dọc `720×1280` (`MAE = 8.976 m`) | Phiên `/boost` nền `boost-01-baseline.json` (`21/234` det trùng, `0.00%` đạt `±15%` trên khung dọc) | `SafetyAnalyzer` chưa nối `cross_class_nms`; dùng cố định `focal_norm = 0.85` bất kể tỷ lệ khung dọc/ngang | Tích hợp `cross_class_nms`, chuẩn hóa tiêu cự đẳng hướng $f_{\text{base}}\sqrt{W/H}$ và `DistanceDiagnosisEngine` + Kalman; trùng lặp giảm về **`0.00%`**, đạt **`100%`** ngưỡng `±15%` | **Đã sửa** |
| **BUG-06** | `AttributeError` khi gọi `SemanticRoadVerifier` trong chuẩn bị dataset (`CRITICAL × 4`) | `boost-01-baseline.md`: `prepare_dataset.py:331,342` và `merge_public_datasets.py:199,209` | Gọi sai tên phương thức `.infer_mask(...)` và `.is_valid_obstacle(...)` không tồn tại trên `SemanticRoadVerifier` | Đổi sang đúng hợp đồng API `sem_verifier.predict_mask(...)` và `sem_verifier.verify_box(..., frame_w=..., frame_h=...)` | **Đã sửa** |

### 3.3. Kiểm thử bổ sung
- **Kết quả chạy Unit & Integration Test (`.\run_all_tests.ps1`) ngày 28/12/2026 (sau khi thêm OTA Model LAN):**
  - Python (`tests/test_adas_pipeline.py`): **21 / 21 PASS** trong `5.492s` (gồm cả kiểm thử tích hợp HTTP Sync Server `POST /api/memories`, `POST /api/export-dataset`, `GET /api/models`, `GET /models/<name>`).
  - Android Gradle JVM Tests: **`testDebugUnitTest` (18/18 PASS)** và **`testReleaseUnitTest` (18/18 PASS)** — `BUILD SUCCESSFUL in 25s` (tổng **57 / 57 lượt kiểm thử**).
- **Kết quả quy trình kiểm toán tự động `/boost` (`outputs/boost_sessions/boost-03-final.md`):**
  - **Static Audit:** `PASS` (`py_compile` 19/19 file, 0 vi phạm AST SQLite, 100% parity Python–Android).
  - **Distance Benchmark (240 mẫu tổng hợp + 3 video Tam Đảo):** `PASS` (`hybrid_kalman` đạt `MAE = 0.382 m`, `RMSE = 0.640 m`, `Jitter MAD = 0.072 m`, `100.00%` mẫu trong `±15%`).
  - **Real-Video End-to-End Smoke:** `PASS` (15 frames đại diện từ 3 video Tam Đảo, ghi nhận 10 memories hợp lệ).
- **Đóng gói APK Release (`.\build_all_apks.ps1`):** cả 3 biến thể `arm64-v8a` (51.76 MB), `armeabi-v7a` (46.60 MB), `universal-ARM` (64.22 MB) đều `BUILD SUCCESSFUL` và ký bằng `adventure-release.jks`.
*(Chụp ảnh màn hình terminal kết quả `.\run_all_tests.ps1` và `.\run_boost.ps1` để đính kèm vào bản báo cáo nộp).*

---

## 4. Setup, Vận hành và Bảo trì hệ thống

### 4.1. Hướng dẫn cài đặt (Setup)
1. **Chuẩn bị môi trường trên PC (Windows 10/11):**
   - Cài **Python 3.11+** (đã cài tại `C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe`), **JDK 17**, **Android SDK (API 34 + platform-tools `adb.exe`)** và Arduino IDE (nếu nạp firmware ESP32).
   - Cài các thư viện Python cần thiết:
     ```powershell
     pip install opencv-python numpy torch ultralytics onnxruntime pillow timm
     ```
2. **Cấu hình môi trường & khóa ký (không sử dụng file `.env` riêng):**
   - Kiểm tra `android-app/local.properties` trỏ đúng thư mục Android SDK (ví dụ `sdk.dir=C:\\Android\\Sdk`).
   - Kiểm tra `android-app/keystore.properties` trỏ tới `keystore/adventure-release.jks` nếu build APK Release (tệp này chứa thông tin ký nên giữ nội bộ, không đẩy mật khẩu lên kho công khai).
3. **Khởi tạo / Tạo cơ sở dữ liệu thực nghiệm:**
   - Các cơ sở dữ liệu SQLite (`outputs/memory.db`, `server_data/server_memories.db`, `adventure_memories.db`, `field_telemetry.db`) tự động khởi tạo schema khi chạy lần đầu. Để sinh dữ liệu PoC trên PC từ video gốc:
     ```powershell
     & "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe" src/run_poc.py
     ```
4. **Lệnh chạy, kiểm thử và build APK thực tế:**
   ```powershell
   # 1. Chạy menu thử nghiệm ADAS / Phổ 3D / Smart Recall trên PC
   .\run_pc_demo.bat

   # 2. Chạy Sync Server & Web Dashboard (cổng 8765)
   .\run_sync_server.bat

   # 3. Chạy toàn bộ 54 lượt kiểm thử (20 Python + 17 Debug + 17 Release Android)
   .\run_all_tests.ps1

   # 4. Chạy phiên kiểm toán & benchmark đầy đủ /boost
   .\run_boost.ps1 -Session "boost-03-final" -Mode "full"

   # 5. Đóng gói 3 bản APK Release (qua subst ổ đĩa ASCII tránh lỗi đường dẫn tiếng Việt)
   .\build_all_apks.ps1

   # 6. Cài trực tiếp lên điện thoại Android qua cáp USB (tự cấp quyền & mở app)
   .\install_phone.ps1 -PushSampleVideo
   ```

### 4.2. Triển khai và Vận hành
- **Môi trường vận hành thực tế:**
  - **Mobile Edge (Offline):** Ứng dụng Android cài từ APK Release chạy độc lập trên điện thoại (mục tiêu **Redmi Note 12 Pro 4G**), không cần Internet khi đang lái xe.
  - **PC Workstation & LAN Server:** Chạy cục bộ trên Windows để huấn luyện/xuất ONNX và mở `ThreadingHTTPServer` tại `0.0.0.0:8765` cho phép điện thoại đồng bộ qua Wi-Fi nội bộ khi dừng nghỉ.
  - **Hardware Node:** ESP32 nối Radar `HLK-LD2450` (và tùy chọn ToF `VL53L5CX`) phát BLE Nordic UART Service (`6E400001-B5A3-F393-E0A9-E50E24DCCA9E`).
- **Cách theo dõi log khi có sự cố:**
  - Phía Sync Server: theo dõi trực tiếp stdout/stderr trên cửa sổ console `run_sync_server.bat` (mã HTTP và lỗi parse JSON).
  - Phía Pipeline/Audit: kiểm tra file báo cáo chi tiết `outputs/boost_sessions/<session>.md` và `.json`.
  - Phía Android: kết nối cáp USB và xem log theo tag bằng lệnh:
    ```powershell
    adb logcat -s AdventureCopilot YoloOnnxDetector RadarBleClient ServerSyncClient
    ```
    Ngoài ra có thể kiểm tra nhật ký sự kiện thực địa trong bảng `field_events` (`field_telemetry.db`) hoặc xuất CSV qua `GET /api/field-trips/export-csv`.
- **Phương án sao lưu (Backup) dữ liệu:**
  - Sao lưu định kỳ các thư mục: `outputs/` (`memory.db`, `memory_index.json`, `captures/`), `server_data/` (`server_memories.db`, `images/`), `datasets/external_samples/`, `models/` và bộ khóa ký `android-app/keystore/adventure-release.jks` + `keystore.properties` sang ổ lưu trữ ngoài.

### 4.3. Trải nghiệm bảo trì
- **Tình huống 1 — Sửa lỗi sai lệch mô hình sau khi đưa lên di động:** Sau khi xuất `yolo26n_depth.onnx` sang Android ở phiên bản `v1.3.0`, kết quả đo khoảng cách thực nghiệm trên Android lệch tới `MAE = 7.128 m` so với PyTorch PC. Nhóm đã kiểm chứng từng bước tiền xử lý tensor và phát hiện Ultralytics `DepthPredictor` dùng `scale_fill = True` (stretch-resize) thay vì letterbox viền xám `114`. Sau khi sửa `YoloOnnxDetector.kt:runDepthPass` và `DistanceEstimator.kt:sampleDirectDepthMap`, sai lệch giảm còn `MAE = 0.013 m`, đồng thời bổ sung regression test kiểm tra parity PyTorch–ONNX để tránh tái diễn.
- **Tình huống 2 — Nâng cấp và chuẩn hóa quy trình kiểm toán bảo trì:** Sau khi hệ thống chạy xong PoC `v1.2.0`, nhóm đã bổ sung gói dữ liệu ToF `tof_min_m` trong `RADAR_V2` (`esp32_radar_bridge.ino`, `SensorFusionEngine.kt`, `spectral_fusion.py`), thêm `requestMtu(185)` cho BLE để không bị cắt gói tin dài, và xây dựng công cụ tự kiểm toán 4 pha `/boost` (`src/boost_session.py`, `run_boost.ps1`) nhằm phát hiện sớm mọi lỗi hợp đồng API hoặc lệch hằng số giữa Python và Kotlin.
- **Tự đánh giá khả năng bảo trì mã nguồn:**
  - *Điểm đạt được:* Mã nguồn phân tách module rõ ràng theo chức năng (`distance_models.py`, `safety_warning.py`, `spectral_fusion.py`, `smart_capture.py`, `sync_server.py` bên PC; các package `ai/`, `sensor/`, `memory/`, `service/`, `ui/` bên Android) và có bộ kiểm toán tự động 54 lượt unit test + AST audit khóa chéo parity giữa hai ngôn ngữ.
  - *Điểm cần cải thiện:* (1) `MainActivity.kt` và `src/sync_server.py` (872 dòng, nhúng trực tiếp HTML/CSS/JS trong chuỗi Python) còn ôm đồm nhiều trách nhiệm, cần tách ViewModel/Repository trên Android và tách template HTML ra tệp riêng trên server; (2) Cần bổ sung tệp `requirements.txt` ghim phiên bản thư viện Python, commit gọn các thay đổi `v1.3.0` theo quy ước nhánh Git chuẩn (`feat/`, `fix/`), và thực hiện nghiệm thu thực địa đầy đủ trên máy Redmi Note 12 Pro 4G gắn ESP32/Radar thật ngoài trời.
