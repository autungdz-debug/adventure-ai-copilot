# Báo Cáo Phiên Làm Việc `/boost` & Nhật Ký Sửa Chữa Kỹ Thuật

Ngày cập nhật: 28/12/2026

## 1. Kiến trúc Quy trình `/boost` (R2)

Lệnh chuẩn `/boost` được thiết kế để phân tích tĩnh, kiểm thử đơn vị/tích hợp, đo chuẩn độ chính xác chẩn đoán khoảng cách và chạy thử nghiệm khói (end-to-end smoke) trên video thực tế theo chu trình đóng vòng: phát hiện lỗi gốc -> sửa tận gốc -> kiểm chứng lại cho tới khi không còn cảnh báo `CRITICAL` hoặc `HIGH`.

### Thành phần triển khai
- **Đặc tả quy trình:** `.agents/workflows/boost.md`
- **Runner thực thi:** `src/boost_session.py` + `run_boost.ps1`
  ```powershell
  # Chạy phiên đầy đủ (Static Audit + Python/Android Tests + Distance Benchmark + Video Smoke)
  .\run_boost.ps1 -Session "<session-id>" -Mode "full"

  # Chạy nhanh khi lặp sửa lỗi cục bộ
  .\run_boost.ps1 -Session "<session-id>" -Mode "quick" -SkipAndroid -SkipVideoSmoke
  ```
- **4 pha kiểm định tự động trong mỗi phiên `/boost`:**
  1. **Static & Contract Audit (`static_audit`):** biên dịch `py_compile` toàn bộ `src/*.py` và `tests/*.py`; phân tích AST phát hiện rò rỉ kết nối `sqlite3.connect(...)` (bắt `with sqlite3.connect(...)` và kết nối không bọc `contextlib.closing(...)` hay `.close()`), bắt sai tên phương thức trên `SemanticRoadVerifier` / `DepthSceneVerifier`; kiểm tra đồng bộ `TARGET_CLASSES` & `REAL_HEIGHT_METERS` giữa `src/safety_warning.py` và `SafetyModels.kt`; kiểm tra hiện diện các artifact nâng cấp (`src/distance_models.py`, `DistanceEstimator.kt`, `models/yolo26n_depth.onnx`, `assets/yolo26n_depth.onnx`), tích hợp `build_all_apks.ps1` (`subst` ổ đĩa ASCII), và khả năng nạp model `.pt`/`.onnx`.
  2. **Unit & Integration Test Suite (`tests`):** chạy `tests/test_adas_pipeline.py` và Android Gradle `testDebugUnitTest` + `testReleaseUnitTest` qua ánh xạ ổ đĩa ASCII tạm (`subst`) để tránh lỗi classpath tiếng Việt trên Windows Java 17.
  3. **Distance Diagnosis Accuracy Benchmark (`distance_benchmark`):** chạy `src/distance_benchmark.py --real-videos` (đối chiếu 240 mẫu tổng hợp có GT 3D và 3 video Tam Đảo không GT), kiểm tra ngưỡng mục tiêu (`MAE` giảm `>= 40%`, `RMSE` giảm `>= 40%`, `Jitter` giảm `>= 35%`, `0` box trùng lặp liên lớp).
  4. **Real-Video End-to-End Smoke (`video_smoke`):** chạy liên hoàn `SafetyAnalyzer` -> `SpectralFusionVisualizer` -> `SmartMemoryStore` trên 15 frame đại diện từ 3 video Tam Đảo (`clear_landscape_1795749985973`, `portrait_turn_1795856273230`, `dense_fog_1795749986287`), kiểm tra kích thước canvas `(720, 1280, 3)` và ghi nhận bộ nhớ SQLite.
- **Đầu ra & mã thoát:** ghi `outputs/boost_sessions/<session_id>.json` và `.md`; trả về `exit_code = 0` **chỉ khi** `CRITICAL = 0`, `HIGH = 0`, mọi test pass và benchmark đạt ngưỡng.

---

## 2. Phiên 1 — `boost-01-baseline` (Kiểm toán Nền trước Nâng cấp)

- **Thời điểm chạy (UTC):** `2026-12-27T13:26:20Z` (`20:26:20` giờ VN)
- **Chế độ & Thời lượng:** `full` — `43.31s`
- **Kết quả tổng thể:** **`FAIL` (`exit_code = 1`)**
- **Tổng hợp phát hiện:** **`CRITICAL = 4`**, **`HIGH = 13`**, `MEDIUM = 0`, `LOW = 0` (tổng 17 lỗi/khoảng trống).

### 2.1. Danh sách 17 phát hiện trong `boost-01-baseline`

| Mức độ | Mã lỗi (`ID`) | Tập tin & Dòng | Mô tả lỗi phát hiện | Nhóm lỗi |
| :--- | :--- | :--- | :--- | :--- |
| **CRITICAL** | `INVALID_VERIFIER_API_src/merge_public_datasets.py_199_infer_mask` | `src/merge_public_datasets.py:199` | Gọi `.infer_mask(...)` không tồn tại trên `SemanticRoadVerifier` (gây `AttributeError`) | **B1** |
| **CRITICAL** | `INVALID_VERIFIER_API_src/merge_public_datasets.py_209_is_valid_obstacle` | `src/merge_public_datasets.py:209` | Gọi `.is_valid_obstacle(...)` không tồn tại trên `SemanticRoadVerifier` | **B1** |
| **CRITICAL** | `INVALID_VERIFIER_API_src/prepare_dataset.py_331_infer_mask` | `src/prepare_dataset.py:331` | Gọi `.infer_mask(...)` không tồn tại trên `SemanticRoadVerifier` | **B1** |
| **CRITICAL** | `INVALID_VERIFIER_API_src/prepare_dataset.py_342_is_valid_obstacle` | `src/prepare_dataset.py:342` | Gọi `.is_valid_obstacle(...)` không tồn tại trên `SemanticRoadVerifier` | **B1** |
| **HIGH** | `SQLITE_WITH_LEAK_src/recall_cli.py_15` | `src/recall_cli.py:15` | Dùng `with sqlite3.connect(...)` không đóng connection trên Windows (gây khóa file) | **B2** |
| **HIGH** | `DISCONNECTED_VERIFIERS_SAFETY_ANALYZER` | `src/safety_warning.py` | `SafetyAnalyzer` chưa tích hợp `cross_class_nms` và `DistanceDiagnosisEngine` | **B3** |
| **HIGH** | `REAL_VIDEO_CROSS_CLASS_DUPLICATES` | `src/safety_warning.py` | Video thực tế ghi nhận **21 box trùng liên lớp / 234 det (`8.97%`)** | **B3** |
| **HIGH** | `SPECTRAL_UNCALIBRATED_DEPTH` | `src/spectral_fusion.py:74` | `MonocularDepthEstimator` mặc định công thức MiDaS chưa hiệu chuẩn | **B3** |
| **HIGH** | `SPECTRAL_RAW_INDEX_TARGET_MATCH` | `src/spectral_fusion.py:281` | `_draw_targets_on_bev` ghép `hw_targets` với `detections` theo chỉ số `idx` thô | **B3** |
| **HIGH** | `BENCHMARK_BASELINE_ONLY` | `src/distance_benchmark.py` | Chưa có `src/distance_models.py`, chỉ chạy được `baseline_pinhole` | **B3** |
| **HIGH** | `MISSING_DISTANCE_MODELS_PY` | `src/distance_models.py` | Chưa có module mô hình chẩn đoán khoảng cách đa tín hiệu | **B3** |
| **HIGH** | `MISSING_DEPTH_ONNX_MODEL` | `models/yolo26n_depth.onnx` | Chưa xuất mô hình độ sâu ONNX cho triển khai mobile | **B3/B4** |
| **HIGH** | `MISSING_ANDROID_DEPTH_ONNX` | `android-app/app/src/main/assets/yolo26n_depth.onnx` | Thiếu asset `yolo26n_depth.onnx` trong ứng dụng Android | **B4** |
| **HIGH** | `MISSING_DISTANCE_ESTIMATOR_KT` | `android-app/.../ai/DistanceEstimator.kt` | Thiếu bộ ước lượng & Kalman khoảng cách trên Android | **B4** |
| **HIGH** | `PARITY_REAL_HEIGHT_METERS` | `android-app/.../ai/SafetyModels.kt` | Thiếu 7 nhãn trong `REAL_HEIGHT_METERS` Android (`bollard`, `pothole`, `road barrier`, `road sign`, `rock`, `traffic cone`, `traffic sign`) | **B4** |
| **HIGH** | `ANDROID_DETECTOR_LEGACY_DISTANCE` | `android-app/.../ai/YoloOnnxDetector.kt` | Chưa có `DistanceEstimator`/`DistanceKalmanTracker`, cross-class NMS và depth ONNX | **B4** |
| **HIGH** | `BUILD_APK_NON_ASCII_PATH` | `build_all_apks.ps1:15` | Gọi Gradle trực tiếp trong đường dẫn tiếng Việt không qua `subst` ổ đĩa ASCII | **B4** |

### 2.2. Chỉ số nền ghi nhận ở Phiên 1
- **Static Audit:** `FAIL` (`py_compile`: `18/18` file).
- **Tests:** `PASS` (Python: `10/10` trong `8.82s`; Android Debug+Release: `PASS` trong `11.63s`).
- **Benchmark Tổng hợp 240 mẫu (`baseline_pinhole`):** `MAE = 5.167 m`, `RMSE = 7.556 m`, `<= ±15% = 43.33%`, `Jitter MAD = 1.335 m`, `Jitter STD = 3.803 m` (`portrait_720x1280`: `0.00%` đạt `±15%`).
- **Video Thực tế (60 frames):** `234` detections, `21` trùng liên lớp (`8.97%`), `MAD(Δd) = 0.900 m`, `<=16m MAE vs yolo26n-depth = 10.416 m` (`within 25% = 8.46%`), trung bình `104.1 ms/fr` (`9.60 FPS`).
- **Video Smoke:** `PASS` (`15` frames, `186.9 ms/fr`, `5.35 FPS`, `10` memories).

---

## 3. Ma trận Khắc phục Kỹ thuật (Root Cause -> Fix -> Regression Test)

| Nhóm lỗi | Nguyên nhân gốc rễ | Tập tin sở hữu đã sửa | Biện pháp khắc phục triệt để | Kiểm thử hồi quy đã bổ sung |
| :--- | :--- | :--- | :--- | :--- |
| **B1** (`CRITICAL`) | `prepare_dataset.py` và `merge_public_datasets.py` gọi sai tên phương thức `infer_mask` / `is_valid_obstacle` khi dùng `SemanticRoadVerifier` | `src/prepare_dataset.py` (dòng 331, 344)<br>`src/merge_public_datasets.py` (dòng 199, 210) | Đổi sang đúng hợp đồng API của `src/ai_verifiers.py`: `sem_verifier.predict_mask(...)` và `sem_verifier.verify_box(..., frame_w=..., frame_h=...)` | Kiểm toán AST trong `src/boost_session.py` (`test_boost_static_audit_clean`) + `test_public_dataset_merge_81cls_and_fog_aug` + `test_server_accepted_import_to_yolo_labels` |
| **B2** (`HIGH`) | `src/recall_cli.py:15` dùng `with sqlite3.connect(...)` chỉ commit/rollback chứ không đóng file descriptor trên Windows | `src/recall_cli.py` (dòng 4, 16) | Bọc kết nối bằng `with closing(sqlite3.connect(db_path)) as conn:` | Kiểm toán AST `_check_sqlite_ast` xác nhận 0 điểm rò rỉ trên toàn bộ `src/*.py` & `tests/*.py` |
| **B3** (`HIGH`) | `SafetyAnalyzer` tách rời `ai_verifiers.py`; ước lượng khoảng cách 1 tín hiệu pinhole; `spectral_fusion.py` dùng công thức MiDaS tùy ý & khớp target theo `idx` | `src/distance_models.py` (mới)<br>`src/ai_verifiers.py`<br>`src/safety_warning.py`<br>`src/spectral_fusion.py`<br>`src/export_mobile.py` | - Xây `DistanceDiagnosisEngine` + `KalmanDistanceFilter1D`<br>- Tích hợp `cross_class_nms`, `DepthSceneVerifier`, `TemporalBoxTracker`, tái sử dụng `last_depth_map`<br>- Nâng `MonocularDepthEstimator` ưu tiên `yolo26n-depth.pt` & hiệu chuẩn MiDaS online; sửa `_draw_targets_on_bev` dùng `_match_detection_for_target(angle_deg, dist_m)`<br>- Xuất `models/yolo26n_depth.onnx` (`19.81 MB`), `--with-sem` opt-in | `test_distance_diagnosis_engine_cues_and_calibration`<br>`test_kalman_distance_filter_smoothing_and_spike_gating`<br>`test_safety_analyzer_cross_class_nms_and_depth_reuse`<br>`test_spectral_fusion_depth_orientation_spatial_matching_and_reuse`<br>`test_distance_benchmark_synthetic_thresholds` |
| **B4** (`HIGH`) | Android thiếu `DistanceEstimator`, 7 nhãn `REAL_HEIGHT_METERS`, cross-class NMS, depth ONNX; `build_all_apks.ps1` chưa map ổ đĩa ASCII | `DistanceEstimator.kt` (mới)<br>`SafetyModels.kt`<br>`YoloOnnxDetector.kt`<br>`build_all_apks.ps1`<br>`assets/yolo26n_depth.onnx` | - Triển khai `DistanceEstimator` + `DistanceKalmanTracker` + `sampleDirectDepthMap` (`scale_fill = True`)<br>- Thêm `overrideDistanceMeters` vào `SafetyCorridorEvaluator`<br>- Tích hợp `applyNms` liên lớp, `depthSession` (`runDepthPass`, chạy cách khung, đóng sạch trong `close()`), `build_all_apks.ps1` dùng `subst` ổ đĩa ASCII + `finally { subst /d }` | 7 test mới trong `SafetyAndFusionTest.kt` (`testClassAndPriorsParityWithPython`, `testAspectFocalAndPortraitCalibration`, `testOcclusionWidthFallbackAndSideProfileGuard`, `testGroundPlaneAndNeuralSaturationFusion`, `testDirectScaleFillDepthSampling`, `testKalmanTrackerSmoothingAndOverrideRisk`, `testCrossClassAndSynonymNms`) |
| **Bắt lỗi Parity Tích hợp** | Trong quá trình đồng bộ nhãn mở rộng, nếu đưa các lớp open-vocab (`traffic sign`, `road sign`, `traffic cone`, `road barrier`, `bollard`, `pothole`, `rock`) thành ID `81..87` vào `TARGET_CLASSES` Android sẽ gây lệch với detector 81 lớp (`0..80`) của Python | `android-app/.../ai/SafetyModels.kt`<br>`SafetyAndFusionTest.kt` | Loại bỏ các pseudo-ID `81..87` khỏi `TARGET_CLASSES` Android để giữ khớp đúng **14 ID** với `src/safety_warning.py`, đồng thời giữ đủ **21 nhãn** trong `REAL_HEIGHT_METERS` và `REAL_WIDTH_METERS` | `PARITY_TARGET_CLASSES` và `PARITY_REAL_HEIGHT_METERS` trong `boost_session.py` + `testClassAndPriorsParityWithPython` (`14 / 21 / 21`) |

---

## 4. Phiên 2 — `boost-02-post-upgrade` (Xác minh Sạch sau Sửa chữa)

- **Thời điểm chạy (UTC):** `2026-12-27T13:35:36Z` (`20:35:36` giờ VN)
- **Chế độ & Thời lượng:** `full` — `42.54s`
- **Kết quả tổng thể:** **`PASS` (`exit_code = 0`)**
- **Tổng hợp phát hiện:** **`CRITICAL = 0`, `HIGH = 0`, `MEDIUM = 0`, `LOW = 0`**

### 4.1. Chi tiết 4 pha xác minh ở Phiên 2
1. **Static & Contract Audit:** `PASS` — `py_compile`: `19/19` file Python; `0` lỗi SQLite/AST; `100%` parity `TARGET_CLASSES` (14) và `REAL_HEIGHT_METERS`/`REAL_WIDTH_METERS` (21) giữa Python và Android; nạp thành công `models/adventure_yolov8n.pt` (`6.21 MB`), `models/pretrained/yolo26n-depth.pt` (`12.40 MB`), `android-app/app/src/main/assets/yolov8n.onnx` (`12.14 MB`) và `yolo26n_depth.onnx` (`19.81 MB`).
2. **Unit & Integration Tests (`.\run_all_tests.ps1`):** `PASS` (**48 / 48 lượt kiểm thử kết hợp**):
   - Python (`tests/test_adas_pipeline.py`): **`16 / 16 PASS`** (`6.99s` tổng quá trình, `4.086s` unittest).
   - Android Debug (`testDebugUnitTest` — `SafetyAndFusionTest`): **`16 / 16 PASS`**.
   - Android Release (`testReleaseUnitTest` — `SafetyAndFusionTest`): **`16 / 16 PASS`** (`11.56s` Gradle Debug+Release).
3. **Distance Diagnosis Benchmark (`src/distance_benchmark.py --real-videos`):** `PASS` (`16.17s`, `thresholds_passed = True`):
   - **Tổng hợp 240 mẫu (`hybrid_kalman` vs `baseline_pinhole`):** MAE `5.167 m -> 0.542 m` (**`-89.51%`**), RMSE `7.556 m -> 0.926 m` (**`-87.74%`**), tỷ lệ `<= ±15%` tăng `43.33% -> 100.00%`, Jitter MAD `1.335 m -> 0.102 m` (**`-92.36%`**), Jitter STD `3.803 m -> 0.505 m` (**`-86.72%`**).
   - **Video thực tế Tam Đảo (60 frames, 199 det):** trùng lặp liên lớp **`0 / 199 (0.00%)`**, `MAD(Δd) = 0.400 m`, MAE tầm gần `<=16 m` vs `yolo26n-depth = 3.147 m` (`61.90%` trong `±25%`), trung bình `151.5 ms/fr` (`6.60 FPS`).
4. **Real-Video End-to-End Smoke:** `PASS` (`15` frames, `285.1 ms/fr` / `3.51 FPS`, `11` memories captured, `risks={'SAFE': 2, 'CAUTION': 3, 'DANGER': 10}`).

### 4.2. Đóng gói APK Release sau Nâng cấp (`.\build_all_apks.ps1`)

Build bằng đường dẫn `subst` ASCII tạm, ký bằng `android-app/keystore/adventure-release.jks`, tích hợp cả `yolov8n.onnx` (`12.14 MB`) và `yolo26n_depth.onnx` (`19.81 MB`) trong `apk_cai_dat/`:

| Tập tin APK Release | Dung lượng trước (`v1.2.0`) | Dung lượng sau (`v1.3.0`) | Trạng thái |
| :--- | ---: | ---: | :--- |
| `apk_cai_dat/AdventureCopilot-arm64-v8a.apk` | 31.93 MB | **51.76 MB** (`54,271,483` bytes) | **BUILD SUCCESSFUL** |
| `apk_cai_dat/AdventureCopilot-armeabi-v7a.apk` | 26.77 MB | **46.60 MB** (`48,860,253` bytes) | **BUILD SUCCESSFUL** |
| `apk_cai_dat/AdventureCopilot-universal-ARM.apk` | 44.40 MB | **64.22 MB** (`67,341,656` bytes) | **BUILD SUCCESSFUL** |

### 4.3. Sửa chữa Thực nghiệm Hậu-Gate-2 (Empirical Challenger Repairs)

Sau phiên `boost-02-post-upgrade`, vòng kiểm chứng thực nghiệm (Gate-2 Empirical Challenger) đối chiếu trực tiếp giữa đầu ra PyTorch `yolo26n-depth.pt`, ONNX Runtime và biên tensor đã phát hiện và khắc phục triệt để thêm 3 lỗi kỹ thuật:

| Hạng mục | Lỗi phát hiện thực nghiệm | Tập tin đã sửa | Khắc phục & Bằng chứng kiểm chứng |
| :--- | :--- | :--- | :--- |
| **1. Tiền xử lý `yolo26n_depth.onnx` trên Android (`scale_fill = True` vs Letterbox)** | Ultralytics `DepthPredictor` dùng `scale_fill = True` (stretch-resize trực tiếp sang `256x256`, không có viền xám `114`). Việc chèn letterbox xám `114` trên Android gây sai lệch **`MAE = 7.128 m`** so với PyTorch. | `YoloOnnxDetector.kt` (`runDepthPass`)<br>`DistanceEstimator.kt` (`sampleDirectDepthMap`)<br>`SafetyAndFusionTest.kt` | Đổi `YoloOnnxDetector.kt:runDepthPass` sang stretch-resize trực tiếp (`dstRect.set(0f, 0f, depthInputSize, depthInputSize)`) và lấy mẫu qua `DistanceEstimator.sampleDirectDepthMap(...)`, đưa sai lệch ONNX vs PyTorch về **`MAE = 0.013 m` (`r = 0.99999`)**; cập nhật regression test `testDirectScaleFillDepthSampling`. |
| **2. Chuẩn hóa shape bản đồ độ sâu (`_normalize_depth_2d`)** | `src/distance_models.py` trước đó chỉ xử lý 2D hoặc `ndim == 3` theo `depth_map[0]`, có thể lỗi hoặc cắt sai khi nhận mảng 1D suy biến, `(H, W, 1)`, `(1, 1, H, W)` hoặc `(1, H, W, 1)`. | `src/distance_models.py` (`_normalize_depth_2d`) | Bổ sung hàm `_normalize_depth_2d` chuẩn hóa an toàn mọi tensor hợp lệ `(H, W)`, `(1, H, W)`, `(H, W, 1)`, `(1, 1, H, W)`, `(1, H, W, 1)` về `float32 (H, W)` liên tục (trả `None` nếu không hợp lệ) tại `_sample_depth_box`, `_collect_road_plane_anchors` và `calibrate_midas_depth_map`. |
| **3. Bảo vệ bbox ngoài khung / đảo ngược & tham số `frame_w/frame_h`** | `_sample_depth_box` chưa chặn sớm box đảo ngược (`x2 <= x1` / `y2 <= y1`) hoặc nằm hoàn toàn ngoài khung `[0, fw] × [0, fh]`; đồng thời kiểm tra lại việc truyền kích thước ảnh vào `SemanticRoadVerifier.verify_box`. | `src/distance_models.py` (`_sample_depth_box`)<br>`src/prepare_dataset.py` | Bổ sung guard kẹp `[0, fw] × [0, fh]` và loại bỏ box đảo/ngoài màn hình trong `_sample_depth_box`; xác nhận `src/prepare_dataset.py` truyền đầy đủ `frame_w=iw, frame_h=ih` vào `sem_verifier.verify_box(...)` đồng bộ với `merge_public_datasets.py`. |

---

## 5. Phiên 3 — `boost-03-final` (Hiệu chuẩn Đẳng hướng 384px, Đồng bộ Phần cứng BLE/ToF & Nghiệm thu Cuối)

- **Thời điểm chạy (UTC):** `2026-12-28T01:05:04Z` (`08:05:04` giờ VN)
- **Chế độ & Thời lượng:** `full` — `69.77s`
- **Kết quả tổng thể:** **`PASS` (`exit_code = 0`, `CRITICAL = 0, HIGH = 0, MEDIUM = 0, LOW = 0`)**

### 5.1. Các lỗi gốc rễ bổ sung đã phát hiện & khắc phục trước Phiên 3
1. **Lệch tiêu cự xoay 90° & lỗi tỷ lệ `obs_wh` trên khung dọc:** Chuyển `estimate_aspect_focal_norm` (`src/distance_models.py`, `DistanceEstimator.kt`) sang chuẩn hóa đẳng hướng $f_{\text{base}} \sqrt{W/H}$ (kèm đọc `CameraCharacteristics` trên `MainActivity.kt`) và đổi `obs_wh` sang tỷ lệ pixel-space `(w_ratio * W) / (h_ratio * H)` để không nhận nhầm xe khung dọc là bị che khuất.
2. **Méo scale `yolo26n-depth` ở `256px`:** Nâng độ phân giải suy luận lên **`384x384`** (`DepthSceneVerifier`, `MonocularDepthEstimator`, `export_mobile.py --aux-imgsz 384`), bổ sung hiệu chuẩn tỷ lệ EMA trực tuyến (`calibrate_yolo_depth_frame` / `calibrateYoloDepthScale`) và tăng trọng số `0.75` khi bị che khuất dọc; đồng thời nâng chuẩn đối chiếu trên video thật của `distance_benchmark.py` lên `imgsz=768`.
3. **Lọc crop biên, sương mù chân trời & ego-mount:** Nối `is_crop_edge_clipped` vào Pass 2/Pass 3 của `SafetyAnalyzer` và `YoloOnnxDetector.kt`; kiểm tra sương mù thêm dải chân trời `[0.15h..0.55h]` (khớp ngưỡng `0.09/0.07`, `110/90` giữa Python và Android); bổ sung lọc góc dưới & mũ bảo hiểm/taplo giữa đáy (`video_utils.py`, `SafetyModels.kt`).
4. **Chuỗi BLE MTU 185, ToF `RADAR_V2` & hiển thị Android:** Thêm `requestMtu(185)` + `onMtuChanged` vào `RadarBleClient.kt`, cho phép ESP32 phát `RADAR_V2` khi chỉ có `VL53L5CX` ToF `< 4.0m`, giải mã `tof_min_m` trong `SensorFusionEngine.kt` & `spectral_fusion.py`, đồng bộ kết quả fusion lên `OverlayView`, truyền `dtSecOverride = 0.2f` cho video MP4, và đưa `depthMap` vào `SpectralFusionView.kt`.

### 5.2. Kết quả `boost-03-final` & Build APK Cuối
- **Static Audit:** `PASS` (`py_compile`: `19/19` file, `0` vi phạm AST/parity).
- **Unit & Integration Tests:** **54 / 54 PASS** (`20/20` Python trong `8.6s`; `17/17` Android Debug; `17/17` Android Release).
- **Distance Benchmark (`240` mẫu GT + 3 video Tam Đảo đối chiếu `768px`):**
  - *Synthetic 240 mẫu (`hybrid_kalman` vs `baseline_pinhole`):* `MAE` `6.502 m -> 0.382 m` (**`-94.12%`**), `RMSE` `8.183 m -> 0.640 m` (**`-92.18%`**), `<= ±15%` từ `5.42% -> 100.00%`, `Jitter MAD` `1.144 m -> 0.072 m` (**`-93.71%`**).
  - *Video Tam Đảo:* `0.00%` trùng lặp liên lớp (`0/165`), `<=16m MAE vs 768px` còn **`1.70 m`** (`portrait_turn`) và **`2.00 m`** (`dense_fog`).
- **Real-Video Smoke:** `PASS` (`15` frames, `10` memories).
- **APK Release (`.\build_all_apks.ps1`, 28/12/2026):** Build thành công cả 3 APK (`arm64-v8a`: `51.76 MB`, `armeabi-v7a`: `46.60 MB`, `universal-ARM`: `64.22 MB`).

---

## 6. Kết luận & Phạm vi Nghiệm thu Ngoài Trời

Toàn bộ các lỗi và điểm cải tiến đã được kiểm chứng sạch ở phiên **`boost-03-final`** (`exit=0`, 54/54 lượt unit/integration test và 3 bản APK Release build thành công). Máy tính hiện chưa kết nối thiết bị **Redmi Note 12 Pro 4G** qua USB (`adb devices` trống), do đó bước cài APK kiểm chứng FPS thực địa, nhiệt độ khi bật `yolo26n_depth.onnx` (`384x384`) và độ chính xác với Radar/ToF thật ngoài đường đèo cần thực hiện trực tiếp khi nạp APK lên thiết bị.
