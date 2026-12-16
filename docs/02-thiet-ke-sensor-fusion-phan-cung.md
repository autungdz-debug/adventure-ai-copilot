# Thiết Kế Phần Cứng & Giao Thức Sensor Fusion (Camera + Radar / LiDAR)

Tài liệu này mô tả cách kết hợp **Camera thực tế** (ghi hình & nhận diện vật thể cho AI Second Brain) với **Cảm biến phát hiện vật cản** (đo khoảng cách chính xác, xuyên sương mù/ban đêm) để hiển thị theo **mô hình Phổ Vật Chất + Camera PiP** và cảnh báo sớm trên **Redmi Note 12 Pro 4G**.

---

## 1. Cấu hình phần cứng khuyến nghị cho xe máy

### Phương án Tiết kiệm & Xuyên sương mù (Tổng ~450k – 850k VNĐ)
| Linh kiện | Mã gợi ý | Vai trò | Chi phí tham khảo |
| :--- | :--- | :--- | :--- |
| **Radar sóng milimet** | **HLK-LD2450** (24GHz, đo 3 mục tiêu, góc ±60°, tầm ~6–8m) hoặc **Radar 77GHz BSD xe máy** (tầm 30–50m) | Phát hiện xe/người & tốc độ tiến lại **xuyên qua sương mù dày, mưa, bóng tối**. | ~150k – 1.2tr |
| **Cảm biến điểm ToF 8×8** *(tùy chọn bổ sung)* | **VL53L5CX** (64 vùng đo 3D cự ly 0.2–4m, giao tiếp I2C) | Tạo bản đồ độ sâu 8×8 vùng cự ly gần (ổ gà, gờ, người tạt đầu sát xe). | ~180k |
| **Vi điều khiển cầu nối** | **ESP32 / ESP32-S3** | Đọc dữ liệu UART từ Radar + I2C từ ToF, đóng gói và gửi không dây qua **Bluetooth BLE** (hoặc dây USB Serial) sang điện thoại. | ~90k – 140k |
| **Nguồn cấp từ xe** | Module hạ áp chống nước `12V -> 5V 3A` (đấu sau ổ khóa ACC) | Nuôi chung cho cả Camera và hộp Sensor ESP32/Radar. | ~60k – 100k |

> **Lưu ý về LiDAR:** Nếu bạn muốn quét điểm 3D/2D sắc nét ngoài trời quang có thể dùng **RPLIDAR A1/C1** (~1.5–2.5tr) nối USB-UART; tuy nhiên trên đèo nhiều sương mù như Tam Đảo, **mmWave Radar** ổn định hơn vì giọt sương làm nhiễu tia laser LiDAR.

---

## 2. Sơ đồ đấu nối ESP32 + Radar HLK-LD2450 (+ VL53L5CX)

```text
  [Ắc-quy 12V (qua khóa ACC)] ──► [Hạ áp 5V 3A] ──► Cấp nguồn 5V cho ESP32 & HLK-LD2450
                                                └──► Cấp nguồn 3.3V (từ ESP32) cho VL53L5CX

  [HLK-LD2450 (24GHz Radar)]
     ├── VCC  ──► 5V
     ├── GND  ──► GND
     ├── TX   ──► GPIO 16 (UART2 RX của ESP32, 256000 baud)
     └── RX   ──► GPIO 17 (UART2 TX của ESP32)

  [VL53L5CX ToF 8x8] (tùy chọn)
     ├── VIN  ──► 3.3V
     ├── GND  ──► GND
     ├── SDA  ──► GPIO 21
     └── SCL  ──► GPIO 22

  [ESP32 Bridge] ──(Bluetooth BLE Nordic UART Service)──► [Redmi Note 12 Pro 4G]
```

- **Lắp đặt vật lý:** Đặt hộp Radar/ESP32 ở **mặt nạ trước xe máy** (vỏ nhựa ABS mỏng không cản sóng 24GHz, tránh che bằng kim loại). Camera góc rộng đặt phía trên hoặc ghi-đông để trùng trục hướng nhìn.

---

## 3. Chuẩn giao thức truyền dữ liệu (`FUSION_PKT`)

Cả firmware ESP32, bộ giả lập PC (`src/spectral_fusion.py`) và ứng dụng Android (`RadarBleClient.kt` / `SensorFusionEngine.kt`) dùng chung một định dạng gói ASCII để đồng bộ tuyệt đối:

- **BLE Service UUID (Nordic UART Service):** `6E400001-B5A3-F393-E0A9-E50E24DCCA9E`
- **BLE TX Notify Characteristic:** `6E400003-B5A3-F393-E0A9-E50E24DCCA9E`
- **Định dạng mỗi dòng dữ liệu (10–20 Hz):**
  ```text
  RADAR:<id>:<dist_m>:<speed_mps>:<angle_deg>;<id2>:<dist_m>:<speed_mps>:<angle_deg>
  ```
  - `id`: Số thứ tự mục tiêu (`1`, `2`, `3`...).
  - `dist_m`: Khoảng cách tới vật cản (mét, ví dụ `4.8`).
  - `speed_mps`: Vận tốc tương đối (`m/s`, số âm = đang tiến lại gần xe mình, ví dụ `-5.2`).
  - `angle_deg`: Góc lệch so với trục thẳng đầu xe (độ, `-45` bên trái đến `+45` bên phải).

---

## 4. Quy tắc hợp nhất Sensor + Camera (Fusion Logic)

| Điều kiện Camera (YOLO + Depth) | Điều kiện Sensor (Radar / ToF) | Mức cảnh báo hợp nhất | Hành động |
| :--- | :--- | :--- | :--- |
| Vật thể trong hành lang Đỏ | `dist_m <= 8.0m` hoặc `TTC <= 2.5s` | **DANGER (Đỏ)** | Còi bíp gấp + TTS + Khóa ảnh hộp đen |
| Sương mù dày (Camera mù/mờ) | Sensor đo có mục tiêu `dist_m <= 10.0m` & tiến lại | **DANGER (Đỏ)** | Cảnh báo xuyên sương dù YOLO chưa thấy rõ |
| Vật thể trong vùng Vàng | `8.0m < dist_m <= 35.0m` | **CAUTION (Vàng)** | Hiện điểm phổ Vàng + nhắc khoảng cách |
| Vùng quét tầm xa 100m (`HORIZON_100M`) | `35.0m < dist_m <= 105.0m` (trong nón `±22°`) | **CẢNH BÁO SỚM 100M** | Nhắc giọng nói sớm + đánh dấu trên Phổ BEV 100m |
| Ngoài hành lang / không mục tiêu | `dist_m > 105.0m` | **SAFE (Xanh)** | Chỉ vẽ phổ khoảng cách nền |

*(Trong đó `TTC = dist_m / abs(speed_mps)` là thời gian dự kiến va chạm Time-To-Collision).*
