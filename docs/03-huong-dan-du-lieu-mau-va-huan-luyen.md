# Hướng Dẫn Chuẩn Bị Dữ Liệu Mẫu & Huấn Luyện Mô Hình (Adventure AI Copilot)

Tài liệu này hướng dẫn quy trình chuẩn hóa cho **từng loại dữ liệu mẫu** khi mở rộng và huấn luyện lại dự án (cả pipeline Python trên PC và mô hình ONNX trên ứng dụng Android).

---

## 1. Quy trình chuẩn với từng loại dữ liệu mẫu

### Loại 1: Video hành trình thực tế (`.mp4`, `.mov`, `.avi`, `.mkv`)
- **Nơi đặt file:** Đặt trực tiếp vào thư mục `video mới/` (hoặc thư mục gốc dự án / `New folder/`). Hệ thống tự động tìm đệ quy và loại bỏ file trùng nội dung bằng mã băm SHA-256.
- **Cách xử lý:**
  1. Chạy `python src/prepare_dataset.py` để trích xuất khung hình theo bước thời gian (`--stride-sec`), lọc sương mù bằng CLAHE, tạo nhãn chuẩn (pseudo-label bằng mô hình teacher `yolov8m.pt`) và tự động loại bỏ nhiễu do ghi-đông/gương/mũ bảo hiểm của chính xe mình ở cạnh dưới màn hình.
  2. Dữ liệu được chia theo đoạn thời gian (**80% đầu video → `train`**, chừa khoảng đệm 1.5s, **20% cuối → `val`**) để tránh rò rỉ khung hình giống nhau giữa tập học và tập kiểm tra.
- **Lưu ý khi quay mẫu mới:** Nên quay đa dạng điều kiện (nắng gắt, bóng cây, sương mù, chiều tối, giao lộ đông xe, công trường có cọc tiêu) và ưu tiên góc quay cố định trên mặt nạ/ghi-đông để giảm rung lắc.

### Loại 2: Ảnh chụp / Khung hình có gắn nhãn đối tượng (`labeled_images/` + `labels/`)
Dùng khi bạn muốn dạy AI nhận diện **những đối tượng mà bộ COCO mặc định chưa có hoặc nhận sai** tại Việt Nam, ví dụ:
- Biển báo giao thông Việt Nam (biển tam giác nguy hiểm, biển cấm, biển chỉ dẫn xanh).
- Cọc tiêu, rào chắn công trình, đống vật liệu lấn đường.
- Ổ gà, đá sạt lở, vũng ngập, gia súc (chó, bò) băng ngang đường.

- **Cách chuẩn bị:**
  1. Gán nhãn bounding box bằng **Label Studio**, **CVAT** hoặc **Roboflow**, xuất theo định dạng **YOLO Detection** (`<class_id> <x_center> <y_center> <width> <height>`, tọa độ chuẩn hóa `0..1`).
  2. Đặt ảnh (`.jpg`/`.png`) vào `datasets/external_samples/labeled_images/` và file `.txt` trùng tên vào `datasets/external_samples/labels/`.
  3. Chạy lại `python src/prepare_dataset.py` để gộp chung với dữ liệu trích xuất từ video.
- **Lưu ý nếu thêm class mới (ngoài 80 lớp COCO):** Cần đồng bộ `names` trong `data.yaml`, cập nhật `TARGET_CLASSES` trong `src/safety_warning.py` và `SafetyCorridorEvaluator.TARGET_CLASSES` trong `android-app/app/src/main/java/com/adventure/copilot/ai/SafetyModels.kt`.

### Loại 2B: Mẫu gợi ý bằng hình ảnh (**Visual Prompt** — `visual_prompts/`) *(Nhanh nhất cho vật cản lạ)*
Khi gặp một loại chướng ngại vật lạ mà YOLO/COCO chưa có tên gọi (như **cọc tiêu tự chế bằng đế bê tông + thanh sắt**, rào chắn tre, thùng phuy...), bạn không cần tự gán nhãn hàng trăm ảnh:
1. Chỉ cần đặt **1 ảnh chụp rõ vật cản** (`.jpg`/`.png`) và **1 file `.txt` cùng tên** khoanh đúng 1–2 hộp giới hạn mẫu (`0 cx cy w h`) vào thư mục `datasets/external_samples/visual_prompts/`.
2. Khi chạy `python src/prepare_dataset.py`, hệ thống dùng **YOLOE Visual Prompt** (`models/teacher/yoloe-11s-seg.pt`) tự động quét các video, đào sâu quanh những đoạn xuất hiện vật cản đó và sinh nhãn lớp `80: road_obstacle` để `train_yolo.py` học thẳng vào mô hình gọn nhẹ cho PC & Android.

### Loại 3: Mẫu âm tính / Ảnh nền sạch (`backgrounds/`)
Rất quan trọng để **giảm báo động giả (False Positives)** — đặc biệt khi camera dính phần đầu xe, gương chiếu hậu, tay lái, mũ bảo hiểm, bóng cây hoặc ánh nắng chói.
- **Cách chuẩn bị:**
  1. Thu thập ảnh đường trống, ảnh chỉ thấy ghi-đông/gương xe của bạn, ảnh lóa nắng/đèn xe ngược chiều không có vật cản nguy hiểm.
  2. Đặt vào `datasets/external_samples/backgrounds/` (không cần nhãn, hoặc kèm file `.txt` rỗng).
  3. Khi train, YOLO coi toàn bộ các vùng này là **nền (background)** và học cách không phát cảnh báo nhầm.

### Loại 4: Dữ liệu cảm biến phần cứng (Radar `HLK-LD2450`, ToF `VL53L5CX`, Con quay hồi chuyển)
- **Định dạng chuẩn:** Chuỗi ASCII từ ESP32/UART theo giao thức:
  ```text
  RADAR:<id>:<dist_m>:<speed_mps>:<angle_deg>;...
  ```
- **Cách sử dụng dữ liệu mẫu:**
  - Dùng để hiệu chỉnh ngưỡng khoảng cách/TTC (`dist_m <= 6.0m`, `TTC <= 2.2s` trong `SensorFusionEngine.kt`) và kiểm tra góc lệch giữa tâm Radar với tâm Camera khi gắn trên mặt nạ xe.
  - Có thể phát lại qua Serial/BLE (`firmware/esp32_radar_bridge/esp32_radar_bridge.ino` với `DEMO_SIMULATION_MODE`) hoặc đưa trực tiếp vào `parse_radar_packet()` trong `src/spectral_fusion.py`.

### Loại 5: Dữ liệu cho AI Second Brain / Smart Recall (Ảnh + Ngữ cảnh + Từ khóa)
- **Hiện tại:** `SmartMemoryStore` (`src/smart_capture.py`) và `MemoryDbHelper.kt` tự động lưu ảnh + sự kiện (`blackbox_incident`, `inattention_alert`, `fog_hazard`, `scenic_moment`, `traffic_landmark`, `caution_traffic`) cùng tags tiếng Việt và GPS vào SQLite.
- **Nếu mở rộng tìm kiếm ngữ nghĩa (Semantic Recall):** Thu thập các cặp `(ảnh khoảnh khắc, câu mô tả tự nhiên bằng tiếng Việt)` để tạo vector embedding bằng mô hình nhẹ (như `MobileCLIP` / `Multilingual-MiniLM`) và lưu vào `sqlite-vec` thay cho tìm kiếm khớp từ khóa thuần túy.

---

## 2. Lệnh chạy toàn bộ quy trình Train → Đánh giá → Xuất Mobile ONNX → Chạy PoC

```powershell
# Bước 1: Chuẩn bị & gán nhãn tự động tập train/val từ toàn bộ video + external_samples
& "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe" src/prepare_dataset.py

# Bước 2: Fine-tune YOLOv8n (320x320) và so sánh chỉ số trước/sau trên tập validation
& "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe" src/train_yolo.py

# Bước 3: Xuất mô hình ONNX (320x320) và đồng bộ sang app Android
& "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe" src/export_mobile.py --sync-android

# Bước 4: Chạy lại phân tích HUD + Smart Capture + cập nhật memory.db & report.md
& "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe" src/run_poc.py

# Bước 5: Tạo video Phổ Vật Chất 3D + Camera PiP cho các video
& "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe" src/run_spectral_demo.py
```
