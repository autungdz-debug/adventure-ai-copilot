# Kế Hoạch & Hướng Dẫn Nâng Cấp Hệ Thống (KH&CN SV 2027)

Tài liệu này tổng hợp các hạng mục nâng cấp đã hoàn thiện trong mã nguồn và quy trình thực hành cho 2 bước phụ thuộc thiết bị/GPU ngoài (train `YOLO26n/s` trên GPU và chạy thực địa trên **Redmi Note 12 Pro 4G**).

## 1. Các nâng cấp đã tích hợp vào mã nguồn
1. **Động lực học tốc độ GPS & TTC động (`GpsSpeedMonitor.kt`, `SpeedDynamicsCalculator`)**
   - Đọc tốc độ thực từ GPS (`km/h`) theo thời gian thực; nếu không có tín hiệu tốc độ trực tiếp từ chip GPS sẽ tự nội suy từ khoảng cách Haversine.
   - Tính **TTC động** theo tốc độ xe máy và vận tốc tiếp cận tương đối của vật cản.
   - Tự động **giảm báo giả khi dừng đèn đỏ / kẹt xe** (`hasGpsFix && speed < 4.1 km/h`): tạm ẩn cảnh báo `CAUTION` cho vật thể đứng yên ngoài `2.5 m`.
2. **Sensor Fusion không gian & Bộ giả lập Radar (`SensorFusionEngine.kt`, `RadarScenarioSimulator.kt`)**
   - Sửa cơ chế ghép Radar–Camera: chuyển từ ghép theo chỉ số mảng (`idx`) sang **ghép theo góc phương vị + khoảng cách** (`matchCandidateIndex`), kèm bộ lọc Alpha-Beta làm mượt quỹ đạo theo từng ID và tự reset track khi đổi mục tiêu (`> 12 m`).
   - Hỗ trợ phân biệt dải đo thực tế của `HLK-LD2450` (`0.5–8.5 m` xuyên sương mù) với dải tầm xa `10–100 m`.
   - Thêm nút **Mô phỏng Radar** trên Android với 3 kịch bản: *Xe cắt ngang*, *Xuyên sương mù*, và *Tầm xa 100m* để kiểm thử & quay video demo trước khi mua mạch ESP32/LD2450.
3. **Ghi Log Thực Địa & Đồng Bộ Nghiệm Thu (`FieldTelemetryLogger.kt`, `sync_server.py`)**
   - Android tự ghi log chuyến đi (`lat, lon, km/h, risk, dist_m, ttc_s, fog_score, inference_ms, objects, radar_source`).
   - Hỗ trợ đánh dấu nhanh khi đang chạy thử: bấm nút **`Cờ Báo giả` / `Cờ Bỏ lọt`** hoặc bấm **phím cứng Giảm âm lượng (`FP`) / Tăng âm lượng (`LATE`)** (kèm xác nhận bằng giọng nói, không cần nhìn màn hình).
   - Server `src/sync_server.py` bổ sung API `/api/field-trips*`, bảng thống kê **TP / FP / LATE / Precision thực địa / AI FPS**, bản đồ lộ trình GPS offline trên Web Dashboard và nút xuất **CSV báo cáo KH&CN**.
4. **Chuẩn bị Pipeline Dữ liệu 81 lớp & `YOLO26n/s` (`merge_public_datasets.py`, `colab_train_yolo26.py`, `YoloOnnxDetector.kt`)**
   - `src/merge_public_datasets.py` ánh xạ nhãn từ **BDD100K, Foggy Cityscapes, Roboflow VN** về chuẩn **81 lớp** (`80 COCO + road_obstacle`), hỗ trợ teacher-completion (`yolo26m.pt` + `SemanticRoadVerifier`) để tránh tụt Precision và tạo ảnh sương mù vật lý bổ sung.
   - `YoloOnnxDetector.kt` tự động nhận kích thước tensor đầu vào từ file ONNX (`320`, `416`, `640`) và hỗ trợ cả định dạng anchor `[1, 4+nc, N]` lẫn end-to-end `[1, N, 6]`, ưu tiên nạp `yolo26n.onnx` (fallback `yolov8n.onnx`).
5. **Firmware ESP32 V2 (`esp32_radar_bridge.ino`)**
   - Thêm gói `RADAR_V2:<ts>:<tof_min>:<crc8>|...` kiểm tra toàn vẹn XOR8, tùy chọn đọc `VL53L5CX` I2C và tối ưu MTU/quảng bá lại BLE khi mất kết nối.

---

## 2. Quy trình gộp dữ liệu công khai & Train `YOLO26n/s` trên GPU / Colab

```powershell
# Bước 1: Gộp bộ dữ liệu công khai (ví dụ Roboflow VN / BDD100K / Foggy Cityscapes đã giải nén theo chuẩn YOLO)
& "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe" src/merge_public_datasets.py `
  --source "D:\datasets_public\roboflow_vn" `
  --tag "vn_road" `
  --fog-aug-ratio 0.25

# Bước 2 (Trên máy có GPU CUDA hoặc Google Colab / Kaggle): Train YOLO26n/s (416px) & xuất ONNX
python src/colab_train_yolo26.py --arch yolo26n --imgsz 416 --epochs 35 --batch 32 --sync-android
```

Sau khi xuất `android-app/app/src/main/assets/yolo26n.onnx`, chạy `.\build_all_apks.ps1` để đóng gói lại APK cài lên **Redmi Note 12 Pro 4G**.
