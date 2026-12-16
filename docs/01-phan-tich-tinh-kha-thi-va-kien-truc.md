# Tài Liệu Thảo Luận: Tính Khả Thi, Phần Cứng & Kiến Trúc Adventure AI Copilot

> Tổng hợp từ phiên thảo luận khởi tạo dự án ngày 27/11/2026 trên bộ video thực tế cung đường Tây Thiên – Tam Đảo.

---

## 1. Mục tiêu sản phẩm

Xây dựng một **Trợ lý đồng hành thông minh cho người đi phượt / lái xe máy (Adventure AI Copilot)** kết hợp 2 trụ cột:
1. **An toàn lái xe (Motorcycle ADAS):** Nhận diện sớm các dấu hiệu tiềm ẩn rủi ro (*Early Risk Factor Detection*) và cảnh báo tức thì qua âm thanh.
2. **AI Second Brain (Smart Capture & Recall):** Tự động ghi lại các khoảnh khắc đáng nhớ / tình huống nguy hiểm mà không cần bấm nút, đồng thời cho phép truy hồi lại ký ức hành trình bằng ngôn ngữ tự nhiên.

---

## 2. Đánh giá tính khả thi (Feasibility)

### 2.1. Công nghệ AI & Thị giác máy tính
- **Khả thi cao (Reactive & Early Risk Detection):** Thay vì cố "tiên tri" các yếu tố vật lý khó đoán (ví dụ đất có sụt hay không), hệ thống tập trung phát hiện sớm các yếu tố rủi ro quan sát được: phương tiện phanh gấp, người đi bộ cắt ngang trong sương mù, cua khuất tầm nhìn, mật độ sương mù cao, hành vi mất tập trung (quay đầu lâu).
- **Chạy 100% Offline (On-Device AI):** Rừng núi và đường đèo thường mất sóng 4G/5G. Các mô hình nhẹ như **YOLOv8-Nano / YOLOv11-Nano** (6–12 MB sau khi lượng tử hóa INT8 sang NCNN/TFLite/ONNX) hoàn toàn chạy thời gian thực trên điện thoại tầm trung.

### 2.2. Bài toán thiết bị ("Chạy trên mọi thiết bị có camera")
- Camera hành trình (GoPro, SJCam, cam giá rẻ) và kính thông minh thường có hệ điều hành đóng hoặc chip yếu, không thể cài trực tiếp app AI nặng.
- **Giải pháp kiến trúc Edge-Hub:** Lấy **Smartphone** làm bộ não xử lý trung tâm, nhận luồng video từ camera ngoài qua cáp **USB-C chuẩn UVC (Webcam mode)** để đạt độ trễ siêu thấp (< 50 ms) so với Wi-Fi (200–500 ms).

### 2.3. Điều kiện thực tế khi đi phượt (Pin, Nhiệt độ, Tương tác)
- **Pin & Nhiệt độ:** Áp dụng cơ chế *Adaptive Sampling* (lấy mẫu khung hình thích ứng) và cấp nguồn trực tiếp từ bình ắc-quy xe máy qua bộ hạ áp chống nước `12V -> 5V 3A Type-C` đấu qua ổ khóa ACC.
- **Cảnh báo ưu tiên Âm thanh:** Người lái ở tốc độ 40–70 km/h không thể nhìn màn hình liên tục. Cảnh báo chính đi qua **tai nghe Bluetooth trong nón bảo hiểm** (tiếng bíp tăng dần + giọng nói AI); màn hình phụ ghi-đông (IP67 hỗ trợ Android Auto/CarPlay) đóng vai trò bổ trợ trực quan.

---

## 3. Phân tích 3 kịch bản thực tế từ video Tây Thiên – Tam Đảo

Trong thư mục dự án có 4 file `.mp4` (2 file `1795749986120_...` trùng SHA-256):

| STT | File video | Thông số | Tình huống & Rủi ro chính | Nhiệm vụ AI |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `1795749985973_280893360134707748_6805271962643469232.mp4` | 1280×720, 30 fps, 6.8s | Đường phẳng tiếp cận vòng xuyến / giao lộ Tây Thiên – Tam Đảo, có gờ giảm tốc vàng và xe phía trước. | Cảnh báo khoảng cách xe trước (FCW), nhận diện biển báo / giao lộ (Vision Log). |
| 2 | `1795749986120_280893360134707748_6805271962643469232.mp4` | 720×1280, 30 fps, 15.1s | Leo dốc đèo quanh co gần Villa Phương Nam, cua mù; giây 08–13 người lái quay đầu sang phải ngắm thung lũng. | Cảnh báo mất tập trung (xoay góc nhìn ngang kéo dài), tự động bắt khoảnh khắc phong cảnh (Auto-Vlog). |
| 3 | `1795749986287_280893360134707748_6805271962643469232.mp4` | 720×1280, 30 fps, 20.9s | Khu vực đỉnh sương mù dày đặc (< 10–15 m), đường ẩm trơn, ô tô đỗ lấn đường, taxi phía trước và người đi bộ băng qua đường. | Bộ lọc tăng tương phản sương mù (CLAHE Dehaze), nhận diện người đi bộ & xe sớm trong sương, khóa clip Blackbox khi nguy hiểm. |

---

## 4. Lựa chọn phần cứng & Phương án triển khai

### 4.1. Đánh giá thiết bị xử lý: Redmi Note 12 Pro 4G
- **Cấu hình:** Snapdragon 732G (8 nhân 8nm), GPU Adreno 618, Qualcomm Hexagon 688 DSP, RAM 6GB/8GB, hỗ trợ USB Type-C OTG.
- **Hiệu năng dự kiến:** Chạy YOLOv8n/v11n tối ưu qua **NCNN** hoặc **TFLite/ONNX INT8** đạt khoảng **18–28 ms/frame (35–50 FPS)** — vượt mức tối thiểu 15–20 FPS cho ADAS xe máy.

### 4.2. So sánh các phương án Camera
1. **Hướng khởi đầu được chọn (Hướng 2 — Tối ưu chi phí để PoC):**
   - Dùng **1 camera trước góc rộng (150°–170°)** hỗ trợ **UVC qua Type-C** gắn cố định trên ghi-đông / mặt nạ xe (hoặc cam hành trình giá rẻ có Webcam mode) + cáp Type-C to Type-C ngắn nối trực tiếp vào Redmi Note 12 Pro.
   - Giải quyết ~80% rủi ro phía trước với chi phí ban đầu chỉ vài trăm nghìn đồng; khi ổn định mới mở rộng thêm camera sau.
2. **Nâng cấp lên Camera 360 (khi mở rộng):**
   - Lựa chọn đáng tiền nhất: **Insta360 ONE X2 (cũ ~4.5–5.5 triệu)** nhờ có Webcam Mode (UVC) qua Type-C, chống rung FlowState, chống nước IPX8, vừa sạc vừa chạy.
   - Lựa chọn tiết kiệm: **Insta360 ONE X đời đầu** (cần đầu chuyển Micro-USB sang Type-C, tản nhiệt kém hơn) hoặc **bộ 2 camera trước–sau độc lập** (~1.5–2 triệu, tổng góc nhìn ~340°, nhẹ hơn giải mã cầu 360).
   - **Vị trí gắn:** Ưu tiên gắn ở **đuôi xe / baga sau hoặc ghi-đông**, tránh gắn cam 360 trên nón bảo hiểm (vướng dây điện, mỏi cổ vì gió, góc nhìn rung lắc theo đầu làm AI khó cố định trục xe).

---

## 5. Thiết kế thuật toán & AI Second Brain

### 5.1. Thuật toán cảnh báo phía trước (Safety Corridor)
```text
          [Tầm xa > 20m]  --> An toàn (Xanh - Không báo động)
             \       /
              \  🟡 /     --> Vùng Chú ý (Vàng): Nhắc nhở nhẹ
               \   /
                \🔴/      --> VÙNG NGUY HIỂM (Đỏ): CÒI BÁO ĐỘNG GẤP!
                 |
             [Đầu xe máy]
```
- **Nhận diện đối tượng:** `person`, `car`, `motorcycle`, `bus`, `truck`, `bicycle` bằng YOLOv8n.
- **Đánh giá mức độ rủi ro:** Kết hợp vị trí đối tượng trong vùng hình thang phía trước mũi xe (Safety Corridor) và diện tích / chiều cao tương đối của bounding box để ước lượng độ gần.
- **Bộ lọc sương mù (CLAHE):** Tự động đo độ tương phản / mật độ biên để đánh giá mức sương mù và tăng tương phản cục bộ trước khi suy luận.
- **Phát hiện mất tập trung:** Dùng Optical Flow (chuyển động quang học) phát hiện camera xoay ngang liên tục > ngưỡng thời gian (mô phỏng tình huống quay đầu ngắm cảnh khi đang chạy).

### 5.2. Cơ chế AI Second Brain (Smart Capture & Recall)
- **Smart Capture (Tự động bắt khoảnh khắc):**
  - *Blackbox Incident:* Tự động lưu ảnh/đoạn sự kiện khi xuất hiện cảnh báo `DANGER`.
  - *Scenic / Auto-Vlog:* Tự động lưu khoảnh khắc khi phát hiện chuyển động ngắm cảnh (pan ngang mượt, ít vật cản nguy hiểm) hoặc khung hình phong cảnh đẹp.
  - *Environment / Road Log:* Ghi nhận thời điểm đi vào khu vực sương mù dày đặc hoặc có biển báo/phương tiện mật độ cao.
- **Smart Recall (Truy hồi ký ức):**
  - Mỗi sự kiện được lưu kèm timestamp, tên video nguồn, loại sự kiện, mô tả ngữ nghĩa và nhãn đối tượng vào **SQLite** (trên mobile kết hợp `sqlite-vec` + `MobileCLIP`/`MiniLM` để tìm kiếm vector offline).

---

## 6. Kiến trúc phần mềm 3 tầng (Mục tiêu Android) & Lộ trình

```text
┌────────────────────────────────────────────────────────┐
│  GIAO DIỆN & TƯƠNG TÁC: Kotlin (Native) hoặc Flutter   │
│  (Dashboard, Bản đồ, Thư viện Recall, Hỏi đáp AI)      │
├────────────────────────────────────────────────────────┤
│  BỘ NHỚ KÝ ỨC: SQLite + sqlite-vec (C/C++)             │
│  (Mốc GPS, nhãn ảnh, vector tìm kiếm ngữ nghĩa)       │
├────────────────────────────────────────────────────────┤
│  LÕI AI & CAMERA: C++ / NCNN hoặc ONNX Runtime         │
│  (Đọc cam Type-C UVC qua libuvc, YOLO, Embeddings)     │
└────────────────────────────────────────────────────────┘
```

### Lộ trình 3 giai đoạn
1. **Giai đoạn 1 (Tuần 1–2 — Đang thực hiện trên PC bằng Python):**
   - Viết PoC xử lý trên 3 video Tam Đảo: Safety Warning + CLAHE Dehaze + Smart Capture + SQLite Recall.
   - Đánh giá độ chính xác nhận diện và tỷ lệ báo động giả.
2. **Giai đoạn 2 (Tuần 3–4):**
   - Tối ưu & chuyển đổi mô hình sang `.tflite` hoặc `.param/.bin` (**NCNN**).
   - Bổ sung nhận diện biển báo Việt Nam / OCR nhẹ + embedding tìm kiếm ngữ nghĩa (`MobileCLIP`).
3. **Giai đoạn 3 (Tuần 5–6):**
   - Đóng gói thành ứng dụng Android cho **Redmi Note 12 Pro 4G** (Kotlin/Flutter + `AndroidUSBCamera`), xuất âm thanh cảnh báo ra tai nghe Bluetooth và hỗ trợ màn hình phụ ghi-đông.
