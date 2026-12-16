| Mẫu 1. Phiếu đề xuất đề tài KH&CN cấp sinh viên | |
| :--- | :--- |
| **TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG**<br>**KHOA: Viện Đào tạo Quốc tế** | **CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM**<br>**Độc lập – Tự do – Hạnh phúc** |

# PHIẾU ĐỀ XUẤT
# ĐỀ TÀI KHOA HỌC VÀ CÔNG NGHỆ CẤP SINH VIÊN NĂM 2026

**1. Tên đề tài:**
Nghiên cứu và xây dựng hệ thống hỗ trợ an toàn lái xe máy thông minh ứng dụng trí tuệ nhân tạo biên (Edge AI) kết hợp hợp nhất đa cảm biến và bộ nhớ hành trình (AI Second Brain)

**2. Chủ nhiệm đề tài:**
- Họ tên: `[Điền họ tên sinh viên]` — Mã SV: `[Điền mã SV]`
- Lớp: `[Điền lớp]`
- Ngành đào tạo: Công nghệ thông tin quốc tế
- Số ĐTDĐ: `[Điền SĐT]` — Email: `[username]@ictu.edu.vn`

**3. Cố vấn Khoa học:**
- Họ tên: TS. `[Điền họ tên cố vấn]`
- Đơn vị: Bộ môn `[Điền bộ môn]` - Khoa Công nghệ thông tin
- Email: `[email]@ictu.edu.vn`
- Dự kiến cơ quan phối hợp và triển khai: Viện Đào tạo Quốc tế – Trường Đại học Công nghệ Thông tin và Truyền thông

**4. Lĩnh vực nghiên cứu:**

| Lĩnh vực | Chọn | Lĩnh vực | Chọn |
| :--- | :---: | :--- | :---: |
| Khoa học tự nhiên | ☐ | Khoa học nông nghiệp | ☐ |
| Khoa học kỹ thuật và công nghệ | ☑ | Khoa học xã hội | ☐ |
| Khoa học y, dược | ☐ | Khoa học nhân văn | ☐ |

**5. Tính cấp thiết của đề tài:**
Tại Việt Nam, xe máy là phương tiện di chuyển phổ biến nhất, đặc biệt trên các tuyến đường hỗn hợp và đường đèo dốc khu vực miền núi phía Bắc (như các cung đường tại Thái Nguyên, Tây Thiên – Tam Đảo). Khi di chuyển ở tốc độ 40–70 km/h trên các tuyến đường này, người lái thường xuyên đối mặt với nhiều yếu tố rủi ro như cua khuất tầm nhìn, sương mù dày đặc (tầm nhìn dưới 10–15 m), mặt đường ẩm trơn, phương tiện phía trước phanh gấp, người đi bộ băng qua đường bất ngờ hoặc mất tập trung khi quan sát xung quanh.

Tuy nhiên, các hệ thống hỗ trợ lái xe nâng cao (ADAS) hiện nay còn nhiều hạn chế khi áp dụng cho xe máy:
- Phần lớn chỉ được trang bị trên ô tô chi phí cao, chưa tối ưu cho đặc thù xe máy (rung lắc, không gian lắp đặt hạn chế, người lái không thể nhìn màn hình liên tục).
- Các giải pháp dựa trên điện toán đám mây phụ thuộc kết nối 4G/5G, thường mất tín hiệu tại vùng đèo núi và có độ trễ lớn, không đáp ứng yêu cầu cảnh báo thời gian thực.
- Camera đơn lẻ dễ suy giảm độ chính xác trong sương mù dày hoặc điều kiện thiếu sáng, trong khi các hệ thống LiDAR công nghiệp hay camera 360 cao cấp có giá thành lớn, khó tiếp cận với người dùng phổ thông.
- Thiếu cơ chế tự động ghi nhận, phân loại và truy hồi nhanh các tình huống nguy hiểm (Blackbox) cũng như khoảnh khắc hành trình mà không cần thao tác thủ công gây mất an toàn.

Trong bối cảnh phát triển mạnh mẽ của trí tuệ nhân tạo biên (Edge AI) và Internet vạn vật (IoT), việc nghiên cứu xây dựng hệ thống hỗ trợ lái xe máy chạy **100% ngoại tuyến** trên điện thoại thông minh, kết hợp **hợp nhất dữ liệu camera với cảm biến Radar sóng milimet (mmWave) chi phí thấp** và **AI Second Brain** là rất cần thiết, góp phần nâng cao an toàn giao thông và tạo ra sản phẩm công nghệ có tính ứng dụng thực tiễn cao.

**6. Mục tiêu của đề tài:**
- Xây dựng hệ thống phần mềm hỗ trợ lái xe máy thông minh (**Adventure AI Copilot**) hoạt động **100% ngoại tuyến (On-Device AI)** trên điện thoại Android tầm trung (tham chiếu Redmi Note 12 Pro 4G), kèm bộ công cụ huấn luyện, mô phỏng và đánh giá trên máy tính.
- Ứng dụng mô hình học sâu gọn nhẹ (**YOLOv8n** triển khai qua **ONNX Runtime**) kết hợp bộ lọc tăng tương phản khử sương (**CLAHE**) và phân vùng hành lang an toàn tầm xa tới **100 m** để nhận diện sớm vật cản, cảnh báo va chạm theo thời gian thực và phát hiện hành vi mất tập trung qua âm thanh (còi bíp và giọng nói tiếng Việt).
- Thiết kế và tích hợp phân hệ cảm biến nhúng sử dụng **ESP32** kết nối **Radar mmWave (HLK-LD2450, 24 GHz)** qua **Bluetooth Low Energy (BLE)**, thực hiện hợp nhất đa cảm biến (**Sensor Fusion**) giúp cảnh báo xuyên sương mù và trực quan hóa **Phổ 3D Bird's-Eye View (BEV)**.
- Xây dựng mô-đun **AI Second Brain** cho phép tự động chụp/lưu khoảnh khắc rủi ro hoặc phong cảnh (**Smart Capture**), quản lý chỉ mục bằng **SQLite**, truy hồi thông tin hành trình và đồng bộ dữ liệu nghiệm thu về máy chủ nội bộ phục vụ tái huấn luyện cải thiện mô hình.

**7. Những nội dung nghiên cứu chính:**
- **Nghiên cứu và tối ưu mô hình thị giác máy tính tại biên:** Thu thập và chuẩn hóa dữ liệu video hành trình thực tế (cung đường Tây Thiên – Tam Đảo); huấn luyện bổ sung (fine-tune) mô hình `YOLOv8n (320×320)` kèm cơ chế lọc nhiễu đầu xe/gương chiếu hậu và xuất sang định dạng ONNX; nghiên cứu thuật toán khử sương mù cục bộ (CLAHE), quét sâu điểm tụ đường chân trời 100 m, ước lượng khoảng cách mét theo chiều cao đối tượng, theo dõi tốc độ nở khung hình (*looming rate*) và phát hiện quay đầu mất tập trung (Optical Flow / cảm biến con quay hồi chuyển).
- **Nghiên cứu thiết kế phần cứng cầu nối và thuật toán hợp nhất đa cảm biến (Sensor Fusion):** Thiết kế sơ đồ đấu nối và lập trình firmware cho **ESP32** đọc dữ liệu UART từ Radar `HLK-LD2450` (và tùy chọn cảm biến điểm ToF `VL53L5CX` qua I2C), đóng gói theo chuẩn giao thức `RADAR:...` truyền qua **BLE (Nordic UART Service)**; xây dựng quy tắc hợp nhất Camera + Radar để tính thời gian dự kiến va chạm (TTC), xử lý tình huống sương mù dày và hiển thị bản đồ **Phổ 3D BEV (10–100 m)**.
- **Nghiên cứu phát triển ứng dụng Android thời gian thực và hệ thống đồng bộ dữ liệu:** Phát triển ứng dụng Android (Kotlin) hỗ trợ CameraX, camera ngoài USB UVC (`Camera2 External`), dịch vụ chạy nền (`Foreground Service`), tự khởi động (`BootReceiver`) và xuất cảnh báo âm thanh qua tai nghe Bluetooth; xây dựng **Server nghiệm thu & đồng bộ (`HTTP Sync Server`)** kèm giao diện Web duyệt mẫu Đạt/Báo giả và xuất dữ liệu tự động về tập huấn luyện.
- **Thử nghiệm và đánh giá hệ thống:** Xây dựng bộ kiểm thử tự động cho cả pipeline Python và ứng dụng Android; đánh giá hiệu quả phát hiện rủi ro, lọc sương mù, mức tiêu thụ tài nguyên trên thiết bị di động và độ ổn định khi đóng gói APK phát hành.

**8. Sản phẩm và kết quả dự kiến:**
- **Sản phẩm phần mềm:** Một hệ thống hoàn chỉnh gồm các thành phần:
  - **Ứng dụng di động Android (`Adventure Copilot`):** Chạy 100% ngoại tuyến bằng `ONNX Runtime` + `YOLOv8n`, hỗ trợ camera tích hợp và camera ngoài USB UVC, cảnh báo 4 tầng tầm xa 100 m, màn hình Phổ 3D BEV, kết nối Radar BLE, cảnh báo giọng nói tiếng Việt/còi bíp, lưu trữ AI Second Brain (`SQLite`) và đồng bộ dữ liệu qua mạng LAN.
  - **Bộ công cụ xử lý, huấn luyện và mô phỏng trên PC (Python):** Bao gồm pipeline chuẩn bị dữ liệu – fine-tune – xuất mô hình ONNX, mô phỏng cảnh báo ADAS & Phổ 3D (MiDaS + Radar), phân tích video PoC, truy hồi ký ức (`Recall CLI`) và bộ kiểm thử tự động.
  - **Dịch vụ máy chủ nghiệm thu và đồng bộ (`Sync Server`):** Giao diện Web Dashboard nhận dữ liệu ký ức từ điện thoại, hỗ trợ phân loại mẫu Đạt/Báo giả và xuất tập dữ liệu tái huấn luyện.
  - **Firmware nhúng cho vi điều khiển ESP32:** Chương trình thu nhận dữ liệu Radar `HLK-LD2450` / ToF và truyền phát qua chuẩn Bluetooth BLE.
- **Sản phẩm phần cứng:** 01 bộ nguyên mẫu khối cảm biến cầu nối **ESP32 + Radar mmWave HLK-LD2450** (+ tùy chọn ToF `VL53L5CX`, mạch hạ áp chống nước `12V -> 5V 3A`) phục vụ thử nghiệm hợp nhất đa cảm biến trên xe máy.
- **Sản phẩm khác:** Bộ tài liệu phân tích kiến trúc, thiết kế giao thức Sensor Fusion, hướng dẫn chuẩn bị dữ liệu/huấn luyện và báo cáo kết quả kiểm thử hệ thống.
- **Sản phẩm khoa học:** Không (tập trung vào sản phẩm ứng dụng và báo cáo nghiệm thu cấp trường; có thể phát triển thành bài báo khoa học sinh viên nếu kết quả thực nghiệm đạt yêu cầu).

**9. Kinh phí:** **2.500.000 VNĐ** *(Bằng chữ: Hai triệu năm trăm nghìn đồng)*
*(Dự kiến chi cho: linh kiện phần cứng thử nghiệm gồm cảm biến Radar `HLK-LD2450`, vi điều khiển `ESP32`, cảm biến ToF `VL53L5CX`, mạch nguồn hạ áp `12V -> 5V 3A`, camera USB UVC góc rộng/cáp OTG, hộp vỏ bảo vệ, phụ kiện gá lắp thử nghiệm và chi phí in ấn tài liệu, báo cáo).*

| | | Thái Nguyên, ngày ..... tháng ..... năm 2026 |
| :---: | :---: | :---: |
| **Hội đồng phê duyệt** | **Cố vấn khoa học** | **Sinh viên** |
| *(Ký, ghi rõ họ tên)* | *(Ký, ghi rõ họ tên)* | *(Ký, ghi rõ họ tên)* |
