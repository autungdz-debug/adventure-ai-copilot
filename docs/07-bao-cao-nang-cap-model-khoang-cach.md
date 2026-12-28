# Báo Cáo Kỹ Thuật Nâng Cấp Mô Hình Chẩn Đoán Khoảng Cách (`v1.3.0-distance-boost`)

Ngày cập nhật: 28/12/2026

## 1. Mục tiêu và Tổng quan Nâng cấp (R1)

Bản nâng cấp `v1.3.0-distance-boost` giải quyết triệt để các sai số hệ thống của phép đo khoảng cách đơn nguồn (single-cue pinhole) trong phiên bản `v1.2.0-100m-sync`, đồng bộ hóa kiến trúc đa tín hiệu giữa **Python (PC Pipeline)**, **ONNX Runtime** và **Android Kotlin (`com.adventure.copilot`)**, đồng thời bảo toàn toàn bộ hợp đồng tương thích ngược của cảnh báo tầm xa 100m (`estimate_distance_meters`, `SafetyCorridorEvaluator.estimateDistanceMeters`, `RADAR:` / `RADAR_V2:`, SQLite và HTTP Sync Server).

Kết quả kiểm chứng cuối cùng tại phiên `/boost` **`boost-03-final`** trên bộ chuẩn tổng hợp 240 mẫu (`src/distance_benchmark.py`) và 3 video thực tế Tây Thiên – Tam Đảo (đối chiếu với `yolo26n-depth.pt` ở độ phân giải gốc `768px`) cho thấy:
- **Bộ tổng hợp 240 mẫu có Ground Truth 3D (`d_true`):** `hybrid_kalman` giảm **MAE từ `6.502 m` xuống `0.382 m` (`-94.12%`)**, **RMSE từ `8.183 m` xuống `0.640 m` (`-92.18%`)**, nâng tỷ lệ đạt sai số `<= ±15%` từ **`5.42%` lên `100.00%`**, và giảm nhiễu dao động khung hình (`Jitter MAD`) từ **`1.144 m` xuống `0.072 m` (`-93.71%`)**.
- **Video thực tế Tam Đảo (60 frame mẫu, đối chiếu độc lập với `yolo26n-depth.pt` `768px`):** tỷ lệ khung trùng lặp liên lớp giảm từ **`8.97%` (21/234) xuống `0.00%` (0/165)**, dao động `MAD(Δd)` giữa các frame liên tiếp giảm còn **`0.200–0.700 m`**, và sai lệch tầm gần (`<= 16 m`) so với `768px` depth còn **`1.70 m`** trên video dọc `portrait_turn` và **`2.00 m`** trên video sương mù `dense_fog`.

---

## 2. Phân tích Nguyên nhân Gốc rễ Sai số ở Phiên bản Cũ

Qua rà soát mã nguồn (`src/safety_warning.py`, `src/spectral_fusion.py`, `src/ai_verifiers.py`, `SafetyModels.kt`, `YoloOnnxDetector.kt`) và đo kiểm trên video thực tế Tam Đảo trong phiên `/boost` nền (`outputs/boost_sessions/boost-01-baseline.json`), 5 nhóm nguyên nhân gốc rễ đã được xác định:

1. **Tiêu cự chuẩn hóa cố định (`focal_norm = 0.85`) bỏ qua tỷ lệ khung hình dọc (`720x1280`) vs ngang (`1280x720`):**
   - 5 trên 6 video thực địa Tam Đảo được quay bằng điện thoại cầm dọc (`720x1280`, `aspect = 0.5625`). Trong khung dọc, chiều cao chuẩn hóa `h_ratio = (y2 - y1) / frame_h` của cùng một vật ở cùng cự ly nhỏ hơn đáng kể so với khung ngang (`1280x720`).
   - Áp dụng cố định `focal_norm = 0.85` làm `baseline_pinhole` thổi phồng khoảng cách trên video dọc: trên kịch bản `portrait_720x1280`, **MAE lên tới `8.976 m`**, **RMSE `10.935 m`**, và **`0.00%`** mẫu nằm trong ngưỡng `±15%`.
2. **Che khuất dọc bởi đầu xe / mép khung hình (Hood & Edge Vertical Occlusion):**
   - Khi xe phía trước tiến sát đầu xe máy hoặc bị cắt bởi mép dưới (`y2 >= 0.96`) / mép trên (`y1 <= 0.02`), chiều cao bounding box `h_ratio` bị co ngắn giả tạo trong khi bề rộng vật thể `w_ratio` vẫn phản ánh đúng kích thước thật.
   - Công thức chỉ dùng `h_ratio` khiến khoảng cách đo bị đẩy ra xa giả (ví dụ xe ở `4–14 m` bị đo thành `> 13 m`; kịch bản `occluded_edges` đạt **MAE `7.870 m`**, chỉ **`11.11%`** trong `±15%`).
3. **Các bộ kiểm chứng trong `src/ai_verifiers.py` bị ngắt kết nối khỏi `SafetyAnalyzer`:**
   - Dù `src/ai_verifiers.py` đã có `cross_class_nms`, `DepthSceneVerifier`, `SemanticRoadVerifier` và `TemporalBoxTracker`, lớp `SafetyAnalyzer` trong `src/safety_warning.py` không gọi chúng mà dùng NMS nội lớp đơn thuần và ước lượng khoảng cách từng frame rời rạc.
   - Hậu quả: phát sinh trùng lặp liên lớp (ví dụ cùng 1 xe bị gán đồng thời `car` và `truck` ở 2 khoảng cách khác nhau — ghi nhận **21 cặp trùng lặp / 234 detections = `8.97%`**, đặc biệt trên `portrait_turn_1795856273230` là `12.59%` và `dense_fog_1795749986287` là `12.50%`) và rung giật khoảng cách từng frame (`Jitter STD = 3.803 m`).
4. **MiDaS chưa hiệu chuẩn tuyến tính (`95.0 * (1.0 - 0.90 * d_val)`) và sai logic ghép mục tiêu trong `spectral_fusion.py`:**
   - `MonocularDepthEstimator` mặc định tải `MiDaS_small` (~102.1 ms CPU) và chuyển đổi độ sâu nghịch đảo tương đối `[0..1]` sang mét bằng hệ số tuyến tính cố định tùy ý, không gắn với neo hình học thực tế của cảnh quay; đồng thời `_draw_targets_on_bev` ghép `hw_targets` với `analysis.detections` theo chỉ số mảng thô `idx` thay vì khoảng cách không gian `(angle_deg, dist_m)`.
5. **Thiếu `DistanceEstimator` trên Android và bất đối xứng tiền xử lý khi tích hợp `yolo26n_depth.onnx`:**
   - `SafetyModels.kt` (`REAL_HEIGHT_METERS`) thiếu 7 nhãn (`traffic sign`, `road sign`, `traffic cone`, `road barrier`, `bollard`, `pothole`, `rock`), không bù tỷ lệ khung hình, không fallback theo bề rộng/mặt phẳng đường và không lọc Kalman.
   - `YoloOnnxDetector.kt` dùng `SafetyCorridorEvaluator.estimateDistanceMeters` đơn tín hiệu, chưa có `cross-class/synonym NMS`, và chưa hỗ trợ `yolo26n_depth.onnx` (đòi hỏi phải khớp đúng chế độ `scale_fill = True` của Ultralytics `DepthPredictor` thay vì chèn viền xám `114` kiểu letterbox).

---

## 3. Công thức Toán học & Kiến trúc Các Mô hình Nâng cấp

Toàn bộ logic chẩn đoán khoảng cách trên PC được tập trung tại module mới `src/distance_models.py`, tiêu thụ bởi `src/safety_warning.py`, `src/spectral_fusion.py`, `src/ai_verifiers.py` và `src/distance_benchmark.py`. Phía Android triển khai tương đương tất định tại `android-app/app/src/main/java/com/adventure/copilot/ai/DistanceEstimator.kt`.

### 3.1. Bộ tiền nghiệm kích thước vật lý đồng bộ (21 nhãn)

Cả Python (`src/distance_models.py`, `src/safety_warning.py`) và Android (`SafetyModels.kt`) dùng chung bảng `REAL_HEIGHT_METERS` và `REAL_WIDTH_METERS` cho **21 nhãn** (trong khi `TARGET_CLASSES` giữ đúng **14 ID** mô hình detector: `0, 1, 2, 3, 5, 7, 9, 11, 15, 16, 17, 18, 19, 80`):
- Phương tiện & người: `person (1.65, 0.52)`, `bicycle (1.35, 0.65)`, `motorcycle (1.35, 0.78)`, `car (1.55, 1.78)`, `bus (3.00, 2.50)`, `truck (2.80, 2.35)`.
- Động vật: `cat (0.35, 0.25)`, `dog (0.55, 0.32)`, `horse (1.55, 0.65)`, `sheep (0.85, 0.45)`, `cow (1.50, 0.75)`.
- Biển báo & hạ tầng giao thông: `traffic light (0.80, 0.32)`, `stop sign / traffic sign / road sign (0.75, 0.75)`, `traffic cone (0.70, 0.36)`, `road barrier (1.00, 1.50)`, `bollard (0.90, 0.22)`, `pothole (0.50, 0.90)`, `rock (0.75, 0.85)`, `road_obstacle (1.00, 0.85)`.

### 3.2. Mô hình 1 — `calibrated_geometry` (Hình học bù Aspect + Che khuất Bề rộng + Mặt phẳng Đường)

1. **Bù tiêu cự đẳng hướng bất biến góc xoay (`estimate_aspect_focal_norm`):**
   $$\text{aspect} = \operatorname{clamp}\!\left(\frac{W}{H},\, 0.35,\, 2.50\right), \qquad f_{y,\text{norm}} = \operatorname{clamp}\!\left(f_{\text{base}} \sqrt{\text{aspect}},\, 0.50,\, 1.35\right), \qquad f_{x,\text{norm}} = f_{y,\text{norm}} \cdot \frac{H}{W}$$
   Với $f_{\text{base}} = 0.85$ (hoặc đọc từ `CameraCharacteristics` trên Android): ở `1280x720`, $f_{y,\text{norm}} \approx 1.133$ ($f_{\text{px}} = 816\,\text{px}$); ở `720x1280`, $f_{y,\text{norm}} \approx 0.6375$ ($f_{\text{px}} = 816\,\text{px}$), bảo toàn bất biến khi xoay dọc/ngang và triệt tiêu sai số thổi phồng khung dọc.

2. **Kết hợp Pinhole Chiều cao & Bề rộng theo tỷ lệ pixel-space (`obs_wh`):**
   $$d_h = \frac{H_{\text{real}} \cdot f_{y,\text{norm}}}{\max(h_{\text{ratio}}, 0.007)}, \qquad d_w = \frac{W_{\text{real}} \cdot f_{x,\text{norm}}}{\max(w_{\text{ratio}}, 0.006)}$$
   Tính tỷ lệ quan sát theo **pixel thực** $\text{obs}_{wh} = \frac{w_{\text{ratio}} \cdot W}{h_{\text{ratio}} \cdot H}$ (khắc phục lỗi lệch $W/H$ trên khung dọc khi so sánh với $\text{exp}_{wh} = W_{\text{real}} / H_{\text{real}}$).
   - **Nhìn ngang thân xe (`side_profile`):** nếu nhãn thuộc `{"bus", "truck", "car"}`, không chạm biên và $\text{obs}_{wh} > 2.2 \cdot \text{exp}_{wh}$, giữ nguyên $d_h$ (tránh suy sụp về $d_w$ khi xe buýt/xe tải đi cắt ngang).
   - **Che khuất dọc (`vert_occluded`):** nếu chạm biên trên/dưới ($y_1 \le 0.02$ hoặc $y_2 \ge 0.96$) hoặc $\text{obs}_{wh} > 1.45 \cdot \text{exp}_{wh}$ mà không phải `side_profile`, chuyển trọng số về $d_w$ ($0.10 \, d_h + 0.90 \, d_w$ trên Python; nội suy $0.60\text{–}0.90$ trên Android).
   - **Bình thường:** trộn theo nghịch đảo phương sai $d_{\text{pinhole}} = \frac{\sigma_h^{-2} d_h + \sigma_w^{-2} d_w}{\sigma_h^{-2} + \sigma_w^{-2}}$.

3. **Chiếu hình học mặt phẳng đường (`d_ground`):**
   Áp dụng cho `GROUND_CONTACT_LABELS` (17 nhãn tiếp xúc mặt đường; loại trừ `traffic light`, `stop sign`, `traffic sign`, `road sign`) khi $y_2 < 0.96$:
   $$d_{\text{ground}} = \frac{h_{\text{cam}} \cdot f_{y,\text{norm}}}{y_2 - y_{\text{horizon}}}, \qquad h_{\text{cam}} = 1.25\,\text{m}$$
   Đường chân trời $y_{\text{horizon}}$ khởi tạo tại `0.36` và tự cập nhật EMA ($\alpha = 0.08$, kẹp trong $[0.28, 0.44]$) từ các phương tiện tầm trung/xa không bị che khuất (`10..80m`, `conf >= 0.45`). Trọng số của $d_{\text{ground}}$ giảm mượt về `0` khi $y_2$ tiệm cận đường chân trời ($\Delta y \in [0.015, 0.025]$) hoặc khi bất đồng lớn với $d_{\text{pinhole}}$ để cho ra $d_{\text{geo}}$.

### 3.3. Mô hình 2 — `yolo26n_depth` (Độ sâu Mét Trực tiếp & Chống Bão hòa)

- Sử dụng trọng số cục bộ `models/pretrained/yolo26n-depth.pt` (kiến trúc `yolo26n-depth-log.yaml`, đầu ra đã lấy mũ từ log-depth thành đơn vị **mét trực tiếp**, ~44.8 ms PyTorch / ~19.2 ms ONNX `256x256`), được chuẩn hóa đa dạng tensor `(H, W)`, `(1, H, W)`, `(H, W, 1)`, `(1, 1, H, W)`, `(1, H, W, 1)` qua `_normalize_depth_2d` và bảo vệ biên hộp ngoài khung hình trong `_sample_depth_box`.
- **Lấy mẫu tâm 60% & phân vị thứ 35 (`_sample_depth_box`):** cắt 20% mỗi mép bounding box để loại nền trời/mặt đường tràn vào các silhouette hẹp (xe máy, người đi bộ), sau đó lấy **bách phân vị thứ 35** làm $d_{\text{neural}}$.
- **Đường cong tin cậy & chống bão hòa > 22 m:**
  $$w_{\text{neural}}(d_{\text{neural}}) = \begin{cases} 0.55 & d_{\text{neural}} \le 12\,\text{m} \\ 0.55 \cdot \frac{24 - d_{\text{neural}}}{12} & 12 < d_{\text{neural}} < 24\,\text{m} \\ 0 & d_{\text{neural}} \ge 24\,\text{m} \end{cases}$$
  Đồng thời giảm về `0` nếu $d_{\text{geo}} \ge 22.5\,\text{m}$ khi $d_{\text{neural}} \ge 19.5\,\text{m}$ (vùng bão hòa của `yolo26n-depth`) hoặc hai tín hiệu lệch nhau quá `2.5x` trên `18 m`.
  $$d_{\text{final}} = (1 - w_{\text{neural}}) \, d_{\text{geo}} + w_{\text{neural}} \, d_{\text{neural}}$$

### 3.4. Mô hình 3 — `midas_calibrated` (Hiệu chuẩn Scale-Shift Trực tuyến)

Khi dùng `MiDaS_small` (trả về độ sâu nghịch đảo tương đối $q \in [0, 1]$), `DistanceDiagnosisEngine` giải bài toán khớp tuyến tính:
$$d_{\text{inv}} = a \cdot q + b, \qquad Z = \frac{1}{\max(a \cdot q + b,\, 0.008)}$$
bằng thuật toán **2-point RANSAC kết hợp Trimmed OLS** (`_fit_scale_shift_robust`) trên tập neo `3..40 m` thu từ:
1. Các bounding box tin cậy (`detection_anchors` dùng $1 / d_{\text{geo}}$).
2. Các hàng mặt đường dưới đường chân trời (`_collect_road_plane_anchors` tại `y_norm` $\in \{0.44, 0.50, 0.57, 0.65, 0.73, 0.81, 0.88\}$, loại trừ vùng box vật cản và kiểm tra tính đơn điệu).
Tham số $(a, b)$ được làm mượt EMA liên khung (`0.72 * old + 0.28 * new`) qua bộ đệm tối đa 48 neo, giúp MiDaS giữ đúng thang mét trên toàn dải `1.5..110 m`.

### 3.5. Mô hình 4 — `hybrid_kalman` (Bộ lọc Kalman 1D Vận tốc Không đổi + Innovation Gating)

Mỗi đối tượng được theo dõi bởi `TemporalBoxTracker` (`src/ai_verifiers.py`) gắn một bộ lọc `KalmanDistanceFilter1D` với vector trạng thái $x = [d,\; v_{\text{rel}}]^T$:
- **Dự đoán (`dt_sec`):** $F = \begin{bmatrix} 1 & \Delta t \\ 0 & 1 \end{bmatrix}$, $Q$ theo mô hình gia tốc trắng $\sigma_a = 3.5\,\text{m/s}^2$.
- **Cổng kiểm soát sai số (`Innovation Gating`):** tính sai lệch $\nu = d_{\text{obs}} - d_{\text{pred}}$ và ngưỡng $\gamma = \max(12.0,\; 0.45 \cdot d_{\text{pred}})$.
  - Nếu $|\nu| > \gamma$ trong **1 frame đơn lẻ**: coi là gai nhiễu, khuếch đại phương sai đo $R = (8\sigma)^2$ (Python) / $(4.5\sigma)^2$ (Android) để không kéo vọt khoảng cách.
  - Nếu nhiễu vượt ngưỡng liên tiếp **2+ frame**: tái khởi tạo bộ lọc về $d_{\text{obs}}$ để bám kịp khi đổi mục tiêu thật.
- **Bảo toàn cảnh báo sớm 100m (`Temporal Retention Invariant`):** `SafetyAnalyzer` chỉ dùng `TemporalBoxTracker` để làm mượt khoảng cách và ước lượng `relative_speed_mps` / `looming_rate`; **không loại bỏ** detection ở frame 0, vùng `horizon_100m` hoặc Pass-3 telephoto.
- **Tránh chạy lặp model depth:** `SafetyAnalyzer.analyze_frame(..., depth_map=...)` lưu `last_depth_map` (và `FrameAnalysis.depth_map`), truyền tái sử dụng cho `SpectralFusionVisualizer.render_fusion_frame(..., precomputed_depth_map=...)` để mỗi frame chỉ suy luận depth tối đa 1 lần (và định kỳ mỗi 2 frame nếu không có vật cản gần/trung bình).

---

## 4. Xuất ONNX & Đồng bộ Trên Android (`DistanceEstimator.kt`, `YoloOnnxDetector.kt`)

### 4.1. Xuất `yolo26n_depth.onnx` và tùy chọn `--with-sem`

`src/export_mobile.py` đã được cập nhật (hỗ trợ cả `--end2end` cho YOLO26 và `--aux-imgsz 384`):
- Tự động xuất `models/pretrained/yolo26n-depth.pt` sang `models/yolo26n_depth.onnx` (**`imgsz=384`**, `opset=12`, `simplify=True`, `dynamic=False`) với kích thước **`20,771,689` bytes (`19.81 MB`)**, tensor `[1, 3, 384, 384]` -> `[1, 1, 384, 384]`, độ trễ CPU ONNX `33.8 ms`, kèm hiệu chuẩn tỷ lệ EMA trực tuyến so với các neo hình học tin cậy (`3.5..22 m`) và tăng trọng số `0.75` cho vật thể bị che khuất một phần.
- Giữ `yolo26n_sem.onnx` ở chế độ opt-in qua cờ `--with-sem` để khi chạy `--sync-android` chỉ đồng bộ detector (`yolov8n.onnx` `12.14 MB` hoặc `yolo26n.onnx`) cùng `yolo26n_depth.onnx` (`19.81 MB`) vào `android-app/app/src/main/assets/`, kiểm soát dung lượng APK.

### 4.2. Đồng bộ thuật toán trên Android (`com.adventure.copilot.ai`)

1. **`DistanceEstimator.kt` (`DistanceEstimator` & `DistanceKalmanTracker`):**
   - Triển khai đầy đủ `estimateAspectFocalNorm`, `estimateBoxDistance` (bù aspect, fallback bề rộng khi che khuất, bảo vệ xe ngang thân `SIDE_PROFILE_LABELS`, chiếu mặt phẳng đường `1.25 m`, đường cong bão hòa `yolo26n_depth`), `applyCrossClassNms` (cùng nhóm `SIGN_SYNONYMS`, `HEAVY_VEHICLE_GROUP`, `TWO_WHEELER_GROUP`, `road_obstacle` và cặp `person`–`motorcycle` khi IoU > 0.72), và `DistanceKalmanTracker` theo dõi `[distM, velMps]` kèm innovation gating.
   - **Lấy mẫu depth trực tiếp theo `scale_fill = True` (`sampleDirectDepthMap`):** Kiểm chứng thực nghiệm cho thấy `DepthPredictor` của Ultralytics dùng `scale_fill = True` (stretch-resize trực tiếp toàn khung ảnh sang `[1, 3, 256, 256]`, **không** chèn thanh viền xám `114` kiểu letterbox). Đối chiếu đầu ra ONNX với PyTorch `yolo26n-depth.pt` đạt **`MAE = 0.013 m` (`r = 0.99999`)** khi stretch-resize trực tiếp, trong khi nếu chèn letterbox xám `114` sẽ gây sai lệch **`MAE = 7.128 m`**. Do đó `DistanceEstimator.sampleDirectDepthMap(...)` ánh xạ thẳng tọa độ chuẩn hóa `[0..1]` lên lưới `256x256`, lấy vùng tâm 60% và tính bách phân vị thứ 35.
2. **`SafetyModels.kt`:**
   - `DetectionBox` bổ sung `relativeSpeedMps: Float = 0f` và `distanceSource: String = "GEO_CAL"`.
   - `TARGET_CLASSES` đồng bộ đúng **14 ID** với Python; `REAL_HEIGHT_METERS` và `REAL_WIDTH_METERS` đồng bộ đủ **21 nhãn**.
   - `SafetyCorridorEvaluator.evaluateRiskDetailed` và `evaluateRiskCoords` giữ nguyên chữ ký cũ và thêm `overrideDistanceMeters: Float? = null` để tính rủi ro `DANGER`/`CAUTION`/`SAFE` theo khoảng cách đã qua Kalman thay vì pinhole thô.
3. **`YoloOnnxDetector.kt`:**
   - Nạp tùy chọn `depthSession` cho `yolo26n_depth.onnx` (chạy mỗi 2 frame khi không bị quá nhiệt `thermalThrottled`). Trong `runDepthPass`, ảnh đầu vào được **stretch-resize trực tiếp** (`dstRect.set(0f, 0f, depthInputSize, depthInputSize)`) khớp `scale_fill = True` và lấy mẫu qua `DistanceEstimator.sampleDirectDepthMap(...)`; thay NMS đơn lớp bằng `DistanceEstimator.shouldSuppressCrossClass`, đưa kết quả qua `DistanceKalmanTracker.updateBatch`, truyền `tracked.smoothedDistM` vào `overrideDistanceMeters`, và giải phóng sạch cả `session`, `depthSession`, `depthBitmap` trong `close()`.

---

## 5. Kết quả Kiểm thử Định lượng Trước vs Sau Nâng cấp

Số liệu dưới đây được trích xuất trực tiếp từ `outputs/boost_sessions/boost-01-baseline.json` (2026-12-27T13:26:20Z) và `outputs/boost_sessions/boost-02-post-upgrade.json` (2026-12-27T13:35:36Z) khi chạy `src/distance_benchmark.py --real-videos`.

### 5.1. Bộ chuẩn Tổng hợp 240 mẫu (Có Ground Truth 3D `d_true`)

| Mô hình | Số mẫu | MAE (m) | RMSE (m) | Tỷ lệ `<= ±15%` | Jitter MAD (m) | Jitter STD (m) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_pinhole` (Cũ) | 240 | 5.167 | 7.556 | 43.33% | 1.335 | 3.803 |
| `calibrated_geometry` | 240 | 0.709 | 1.050 | 98.33% | 0.416 | 1.269 |
| `yolo26n_depth` | 240 | 0.553 | 0.931 | 100.00% | 0.254 | 1.209 |
| `midas_calibrated` | 240 | 0.788 | 1.122 | 99.17% | 0.281 | 1.253 |
| **`hybrid_kalman` (Mới)** | **240** | **0.542** | **0.926** | **100.00%** | **0.102** | **0.505** |

- **Mức cải thiện `hybrid_kalman` so với `baseline_pinhole`:**
  - Giảm **MAE:** **`-89.51%`** (mục tiêu `>= 40%` — **ĐẠT**)
  - Giảm **RMSE:** **`-87.74%`** (mục tiêu `>= 40%` — **ĐẠT**)
  - Giảm **Jitter MAD:** **`-92.36%`** / **Jitter STD:** **`-86.72%`** (mục tiêu `>= 35%` — **ĐẠT**)

### 5.2. Phân rã Chi tiết theo 4 Kịch bản Kiểm thử (`boost-02-post-upgrade.json`)

| Kịch bản (Số mẫu) | Mô hình | MAE (m) | RMSE (m) | `<= ±15%` | Jitter MAD (m) | Jitter STD (m) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`landscape_1280x720`** (70) | `baseline_pinhole` | 2.216 | 2.928 | 95.71% | 2.471 | 3.681 |
| | `calibrated_geometry` | 0.894 | 1.260 | 100.00% | 0.960 | 1.824 |
| | `yolo26n_depth` | 0.852 | 1.245 | 100.00% | 0.910 | 1.804 |
| | `midas_calibrated` | 0.901 | 1.262 | 100.00% | 0.870 | 1.851 |
| | **`hybrid_kalman`** | **0.847** | **1.218** | **100.00%** | **0.188** | **0.663** |
| **`portrait_720x1280`** (62) | `baseline_pinhole` | 8.976 | 10.935 | 0.00% | 1.860 | 5.907 |
| | `calibrated_geometry` | 0.766 | 1.162 | 100.00% | 0.640 | 1.412 |
| | `yolo26n_depth` | 0.695 | 1.130 | 100.00% | 0.420 | 1.347 |
| | `midas_calibrated` | 1.007 | 1.365 | 100.00% | 0.555 | 1.367 |
| | **`hybrid_kalman`** | **0.673** | **1.160** | **100.00%** | **0.132** | **0.666** |
| **`occluded_edges`** (54) | `baseline_pinhole` | 7.870 | 9.856 | 11.11% | 0.576 | 1.995 |
| | `calibrated_geometry` | 0.824 | 1.063 | 92.59% | 0.208 | 0.373 |
| | `yolo26n_depth` | 0.393 | 0.570 | 100.00% | 0.099 | 0.186 |
| | `midas_calibrated` | 0.708 | 0.917 | 100.00% | 0.112 | 0.215 |
| | **`hybrid_kalman`** | **0.406** | **0.558** | **100.00%** | **0.055** | **0.113** |
| **`near_range_3_18m`** (54) | `baseline_pinhole` | 1.918 | 2.866 | 57.41% | 0.753 | 1.411 |
| | `calibrated_geometry` | 0.290 | 0.404 | 100.00% | 0.339 | 0.610 |
| | `yolo26n_depth` | 0.161 | 0.235 | 100.00% | 0.167 | 0.350 |
| | `midas_calibrated` | 0.470 | 0.745 | 96.30% | 0.241 | 0.553 |
| | **`hybrid_kalman`** | **0.131** | **0.186** | **100.00%** | **0.045** | **0.172** |

### 5.3. Đối chiếu Chẩn đoán Video Thực tế Tây Thiên – Tam Đảo (Không có GT)

Chú ý: Các video Tam Đảo không có dữ liệu LiDAR chuẩn đi kèm, do đó benchmark đo các chỉ số chẩn đoán không giả lập GT: tỷ lệ trùng lặp liên lớp, độ ổn định liên khung `MAD(Δd)`, độ đồng thuận tầm gần `<= 16 m` với `yolo26n-depth.pt` độc lập, và tốc độ xử lý CPU.

| Video Tam Đảo | Phiên đo | Số Det | Trùng liên lớp | Tỷ lệ trùng | `MAD(Δd)` | MAE `<=16m` vs `yolo26n-depth` | Trong `±25%` (`<=16m`) | Độ trễ (ms/fr) | FPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clear_landscape_1795749985973` (`1280x720`, 20 fr) | Trước (`boost-01`) | 67 | 0 | 0.00% | 1.400 m | 11.414 m | 3.57% | 152.5 | 6.56 |
| | **Sau (`boost-02`)** | 58 | 0 | 0.00% | **0.600 m** | **2.329 m** | **57.45%** | 213.9 | 4.68 |
| `portrait_turn_1795856273230` (`720x1280`, 20 fr) | Trước (`boost-01`) | 135 | 17 | 12.59% | 0.550 m | 9.984 m | 9.16% | 74.7 | 13.40 |
| | **Sau (`boost-02`)** | 113 | **0** | **0.00%** | **0.300 m** | **3.481 m** | **65.14%** | 116.8 | 8.56 |
| `dense_fog_1795749986287` (`720x1280`, 20 fr) | Trước (`boost-01`) | 32 | 4 | 12.50% | 1.800 m | 10.465 m | 21.43% | 85.2 | 11.73 |
| | **Sau (`boost-02`)** | 28 | **0** | **0.00%** | **0.400 m** | **3.316 m** | **50.00%** | 123.9 | 8.07 |
| **Tổng hợp 3 video (60 frames)** | **Trước (`boost-01`)** | **234** | **21** | **8.97%** | **0.900 m** | **10.416 m** | **8.46%** | **104.1** | **9.60** |
| | **Sau (`boost-02`)** | **199** | **0** | **0.00%** | **0.400 m** | **3.147 m** | **61.90%** | **151.5** | **6.60** |

**Nhận xét đánh đổi hiệu năng:** Khi bật kiểm chứng chiều sâu `yolo26n-depth` trên CPU PC (chạy cách khung hoặc khi có vật cản gần/trung bình), độ trễ trung bình tăng từ `104.1 ms` (`9.60 FPS`) lên `151.5 ms` (`6.60 FPS`), đổi lại loại bỏ `100%` box trùng lặp liên lớp, giảm `55.6%` rung giật khoảng cách và giảm gần `70%` sai lệch cự ly tầm gần ở góc quay dọc Tam Đảo. Trên Android, tác vụ depth ONNX chạy `XNNPACK` cách khung và tự tắt khi `thermalThrottled = true` để bảo toàn nhịp thực thi thời gian thực.

---

## 6. Kiểm chứng Tự động Liên quan

- **Python Unit Tests (`tests/test_adas_pipeline.py`):** **20 / 20 PASS** (bổ sung kiểm thử chuẩn hóa tensor depth, hiệu chuẩn EMA depth scale + che khuất, sương mù vùng chân trời, lọc mũ/góc dưới ego-mount, `RADAR_V2` ToF `tof_min_m` và đối chiếu PyTorch vs ONNX `384x384` `scale_fill`).
- **Android JVM Unit Tests (`SafetyAndFusionTest.kt`):** **17 / 17 Debug PASS** và **17 / 17 Release PASS** (bao gồm `testRadarV2TofPropagationEgoCornerAndDepthScale`, `testDirectScaleFillDepthSampling`, `testAspectFocalAndPortraitCalibration`, `testCrossClassAndSynonymNms`).
- Xem chi tiết nhật ký 3 phiên `/boost` (`boost-01-baseline`, `boost-02-post-upgrade`, `boost-03-final`) và ma trận sửa lỗi tại [docs/08-bao-cao-phien-boost-va-sua-chua.md](08-bao-cao-phien-boost-va-sua-chua.md).
