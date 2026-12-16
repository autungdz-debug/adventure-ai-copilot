package com.adventure.copilot

import android.Manifest
import android.annotation.SuppressLint
import android.app.AlertDialog
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.location.LocationManager
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.util.Size
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import androidx.recyclerview.widget.LinearLayoutManager
import com.adventure.copilot.ai.AnalysisResult
import com.adventure.copilot.ai.DetectorPerfMode
import com.adventure.copilot.ai.RiskLevel
import com.adventure.copilot.ai.YoloOnnxDetector
import com.adventure.copilot.audio.VoiceAlertManager
import com.adventure.copilot.camera.ExternalCameraHelper
import com.adventure.copilot.databinding.ActivityMainBinding
import com.adventure.copilot.memory.MemoryDbHelper
import com.adventure.copilot.memory.MemoryEntry
import com.adventure.copilot.sensor.RadarBleClient
import com.adventure.copilot.sensor.RadarTarget
import com.adventure.copilot.sensor.SensorFusionEngine
import com.adventure.copilot.sensors.MotionInattentionMonitor
import com.adventure.copilot.service.CopilotForegroundService
import com.adventure.copilot.sync.ServerSyncClient
import com.adventure.copilot.ui.MemoryAdapter
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var detector: YoloOnnxDetector
    private lateinit var voiceAlerts: VoiceAlertManager
    private lateinit var motionMonitor: MotionInattentionMonitor
    private lateinit var memoryDb: MemoryDbHelper
    private lateinit var memoryAdapter: MemoryAdapter
    private lateinit var radarBleClient: RadarBleClient

    private val analysisExecutor = Executors.newSingleThreadExecutor()
    private var videoTestJob: Job? = null

    @Volatile private var isAiRunning = true
    @Volatile private var isVideoMode = false
    @Volatile private var isSpectralMode = false
    @Volatile private var isCompactHud = false
    @Volatile private var useExternalCamera = false
    @Volatile private var isStandaloneDashcamMode = false

    private val snapshotLock = Any()
    private var snapshotBitmap: Bitmap? = null
    @Volatile private var lastResult: AnalysisResult? = null
    @Volatile private var lastSourceLabel = "Camera"

    @Volatile private var latestHwTargets: List<RadarTarget> = emptyList()
    @Volatile private var radarStatusText: String = "Giả lập"

    // Reusable buffers for zero-GC live camera RGBA frame handling
    private var rgbaBitmap: Bitmap? = null
    private var rotatedBitmap: Bitmap? = null
    private var rotatedCanvas: Canvas? = null
    private val rotateMatrix = Matrix()
    private var compactRgbaBytes: ByteArray? = null
    private var compactRgbaBuffer: ByteBuffer? = null

    // Frame pacing & thermal/system-service caches
    private var lastAnalyzedAtMs = 0L
    private var lastThermalCheckMs = 0L
    private var isThermalHot = false
    private var lastInferenceMs = 0L
    private var lastUsbCheckMs = 0L
    private var cachedUsbStatus = "Cam máy"
    private var lastGpsCheckMs = 0L
    private var cachedGpsLabel = "GPS: Đang dò"

    private val prefs by lazy { getSharedPreferences("copilot_prefs", Context.MODE_PRIVATE) }

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { grants ->
        if (grants[Manifest.permission.CAMERA] == true) {
            startCamera()
        } else {
            Toast.makeText(this, "Cần quyền Camera để chạy ADAS trực tiếp", Toast.LENGTH_LONG).show()
        }
    }

    private val blePermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { grants ->
        val ok = grants.values.all { it }
        if (ok) {
            radarBleClient.startConnect()
        } else {
            Toast.makeText(this, "Cần quyền Bluetooth để kết nối Radar ESP32", Toast.LENGTH_SHORT).show()
        }
    }

    private val videoPickerLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) {
            runVideoSimulation(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        detector = YoloOnnxDetector(this)
        voiceAlerts = VoiceAlertManager(this)
        motionMonitor = MotionInattentionMonitor(this)
        memoryDb = MemoryDbHelper(this)
        memoryAdapter = MemoryAdapter(
            onItemClick = { entry -> showMemoryPreview(entry) },
            onAcceptClick = { entry ->
                lifecycleScope.launch(Dispatchers.IO) {
                    memoryDb.updateAcceptanceStatus(entry.id, "ACCEPTED")
                    withContext(Dispatchers.Main) {
                        Toast.makeText(this@MainActivity, "Đã duyệt nghiệm thu #${entry.id}", Toast.LENGTH_SHORT).show()
                        loadRecallResults(binding.etSearchRecall.text.toString())
                        refreshMemoryCount()
                    }
                }
            },
            onRejectClick = { entry ->
                lifecycleScope.launch(Dispatchers.IO) {
                    memoryDb.updateAcceptanceStatus(entry.id, "REJECTED")
                    withContext(Dispatchers.Main) {
                        Toast.makeText(this@MainActivity, "Đã đánh dấu báo giả #${entry.id}", Toast.LENGTH_SHORT).show()
                        loadRecallResults(binding.etSearchRecall.text.toString())
                        refreshMemoryCount()
                    }
                }
            }
        )

        isStandaloneDashcamMode = prefs.getBoolean("standalone_autostart", false)
        val savedServerUrl = prefs.getString("server_url", "http://192.168.1.100:8765") ?: "http://192.168.1.100:8765"
        binding.etServerUrl.setText(savedServerUrl)

        radarBleClient = RadarBleClient(
            context = this,
            onStatusChanged = { connected, text ->
                radarStatusText = if (connected) "BLE Đã nối" else text
                runOnUiThread {
                    binding.btnConnectRadar.text = if (connected) "Ngắt Radar" else "Radar BLE"
                    Toast.makeText(this, text, Toast.LENGTH_SHORT).show()
                }
            },
            onTargetsReceived = { targets ->
                latestHwTargets = targets
            }
        )

        setupUi()
        motionMonitor.start()
        requestNeededPermissions()
        refreshMemoryCount()
        if (isStandaloneDashcamMode || intent?.getBooleanExtra("from_standalone_boot", false) == true) {
            CopilotForegroundService.start(this)
        }
    }

    private fun setupUi() {
        binding.rvMemories.layoutManager = LinearLayoutManager(this)
        binding.rvMemories.adapter = memoryAdapter

        binding.btnTabDrive.setOnClickListener {
            binding.driveContainer.visibility = View.VISIBLE
            binding.recallContainer.visibility = View.GONE
        }
        binding.btnTabRecall.setOnClickListener {
            binding.driveContainer.visibility = View.GONE
            binding.recallContainer.visibility = View.VISIBLE
            loadRecallResults(binding.etSearchRecall.text.toString())
        }

        binding.btnToggleRun.setOnClickListener {
            isAiRunning = !isAiRunning
            binding.btnToggleRun.text = if (isAiRunning) "Tạm dừng AI" else "Bật AI"
            if (isAiRunning) {
                motionMonitor.start()
            } else {
                motionMonitor.stop()
                binding.overlayView.updateResult(null, 1, 1, isVideoMode)
                binding.tvRiskBanner.text = "TRẠNG THÁI: ĐANG TẠM DỪNG"
                binding.tvRiskBanner.setTextColor(Color.LTGRAY)
            }
        }

        binding.btnToggleSpectral.setOnClickListener {
            isSpectralMode = !isSpectralMode
            applySpectralLayoutMode()
        }

        binding.btnPerfMode.setOnClickListener {
            val next = when (detector.perfMode) {
                DetectorPerfMode.AUTO_ADAPTIVE -> DetectorPerfMode.FAST_1X
                DetectorPerfMode.FAST_1X -> DetectorPerfMode.DETAIL_2X
                DetectorPerfMode.DETAIL_2X -> DetectorPerfMode.AUTO_ADAPTIVE
            }
            detector.perfMode = next
            binding.btnPerfMode.text = "Mode: ${next.labelVi}"
        }

        binding.btnToggleCompact.setOnClickListener {
            isCompactHud = !isCompactHud
            binding.bottomControls.visibility = if (isCompactHud) View.GONE else View.VISIBLE
            binding.btnToggleCompact.text = if (isCompactHud) "Mở nút" else "Thu gọn"
        }

        binding.btnConnectRadar.setOnClickListener {
            if (radarBleClient.isConnected) {
                radarBleClient.disconnect()
            } else {
                connectBleRadarWithPermissions()
            }
        }

        binding.btnToggleAudio.setOnClickListener {
            voiceAlerts.enabled = !voiceAlerts.enabled
            binding.btnToggleAudio.text = if (voiceAlerts.enabled) "Âm: BẬT" else "Âm: TẮT"
        }

        binding.btnManualCapture.setOnClickListener {
            val res = lastResult
            val copyBmp = synchronized(snapshotLock) {
                val src = snapshotBitmap
                if (src != null && !src.isRecycled) src.copy(Bitmap.Config.ARGB_8888, false) else null
            }
            if (copyBmp == null || res == null) {
                Toast.makeText(this, "Hãy bật AI hoặc chạy video trước khi chụp", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            lifecycleScope.launch(Dispatchers.IO) {
                try {
                    val saved = memoryDb.evaluateAndSave(
                        bitmap = copyBmp,
                        sourceLabel = lastSourceLabel,
                        result = res,
                        inattention = false,
                        scenicPan = false,
                        gpsProvider = ::getBestGpsLabelCached,
                        forceManual = true
                    )
                    withContext(Dispatchers.Main) {
                        if (saved != null) {
                            Toast.makeText(this@MainActivity, "Đã lưu khoảnh khắc vào Second Brain!", Toast.LENGTH_SHORT).show()
                            refreshMemoryCount()
                        }
                    }
                } finally {
                    if (!copyBmp.isRecycled) copyBmp.recycle()
                }
            }
        }

        binding.btnPickVideo.setOnClickListener {
            videoPickerLauncher.launch(arrayOf("video/*"))
        }

        binding.btnUseCamera.setOnClickListener {
            useExternalCamera = false
            switchToLiveCamera()
            startCamera()
        }

        binding.btnExternalCam.setOnClickListener {
            val probe = ExternalCameraHelper.probe(this)
            if (probe.camera2ExternalId != null) {
                useExternalCamera = true
                switchToLiveCamera()
                startCamera()
                Toast.makeText(this, "Đã chuyển sang Camera ngoài #${probe.camera2ExternalId}", Toast.LENGTH_SHORT).show()
            } else if (probe.usbUvcConnected) {
                Toast.makeText(
                    this,
                    "Đã thấy USB UVC nhưng máy không mở Camera2 External; dùng Camera máy hoặc Smart Dashcam Android",
                    Toast.LENGTH_LONG
                ).show()
            } else {
                Toast.makeText(this, "Chưa phát hiện Camera USB UVC ngoài qua OTG", Toast.LENGTH_SHORT).show()
            }
        }

        binding.btnStandaloneMode.text = if (isStandaloneDashcamMode) "Độc lập: BẬT" else "Độc lập: TẮT"
        binding.btnStandaloneMode.setOnClickListener {
            isStandaloneDashcamMode = !isStandaloneDashcamMode
            prefs.edit().putBoolean("standalone_autostart", isStandaloneDashcamMode).apply()
            binding.btnStandaloneMode.text = if (isStandaloneDashcamMode) "Độc lập: BẬT" else "Độc lập: TẮT"
            if (isStandaloneDashcamMode) {
                CopilotForegroundService.start(this)
                Toast.makeText(this, "Đã bật chế độ Cam độc lập (Tự chạy nền & mở khi bật nguồn)", Toast.LENGTH_LONG).show()
            } else {
                CopilotForegroundService.stop(this)
                Toast.makeText(this, "Đã tắt chế độ Cam độc lập", Toast.LENGTH_SHORT).show()
            }
        }

        binding.btnSearchRecall.setOnClickListener {
            loadRecallResults(binding.etSearchRecall.text.toString())
        }

        binding.btnCheckServer.setOnClickListener {
            val url = binding.etServerUrl.text.toString().trim()
            prefs.edit().putString("server_url", url).apply()
            binding.btnCheckServer.isEnabled = false
            lifecycleScope.launch(Dispatchers.IO) {
                val (ok, msg) = ServerSyncClient.checkHealth(url)
                withContext(Dispatchers.Main) {
                    binding.btnCheckServer.isEnabled = true
                    Toast.makeText(this@MainActivity, msg, if (ok) Toast.LENGTH_SHORT else Toast.LENGTH_LONG).show()
                }
            }
        }

        binding.btnSyncServer.setOnClickListener {
            syncAcceptedToServer()
        }
    }

    private fun syncAcceptedToServer() {
        val url = binding.etServerUrl.text.toString().trim()
        prefs.edit().putString("server_url", url).apply()
        binding.btnSyncServer.isEnabled = false

        lifecycleScope.launch(Dispatchers.IO) {
            val pending = memoryDb.getAcceptedUnsyncedMemories()
            if (pending.isEmpty()) {
                withContext(Dispatchers.Main) {
                    binding.btnSyncServer.isEnabled = true
                    Toast.makeText(this@MainActivity, "Hãy bấm 'Duyệt ĐẠT' hoặc 'Báo giả' trên mục cần đồng bộ trước", Toast.LENGTH_LONG).show()
                }
                return@launch
            }
            val appVer = try {
                packageManager.getPackageInfo(packageName, 0).versionName ?: "1.1.0"
            } catch (_: Throwable) {
                "1.1.0"
            }
            var okCount = 0
            var failCount = 0
            var lastErr = ""
            for (entry in pending) {
                val res = ServerSyncClient.uploadMemory(url, entry, appVer)
                if (res.ok) {
                    memoryDb.markSynced(entry.id, res.serverId)
                    okCount++
                } else {
                    memoryDb.markSyncFailed(entry.id)
                    failCount++
                    lastErr = res.message
                }
            }
            withContext(Dispatchers.Main) {
                binding.btnSyncServer.isEnabled = true
                val msg = if (failCount == 0) {
                    "Đã đồng bộ $okCount mục lên Server!"
                } else {
                    "Đồng bộ xong: $okCount OK, $failCount lỗi ($lastErr)"
                }
                Toast.makeText(this@MainActivity, msg, Toast.LENGTH_LONG).show()
                loadRecallResults(binding.etSearchRecall.text.toString())
                refreshMemoryCount()
            }
        }
    }

    private fun applySpectralLayoutMode() {
        val density = resources.displayMetrics.density
        if (isSpectralMode) {
            binding.btnToggleSpectral.text = "Phổ 3D: BẬT"
            binding.spectralFusionView.visibility = View.VISIBLE
            val pipW = (148 * density).toInt()
            val pipH = (196 * density).toInt()
            val params = FrameLayout.LayoutParams(pipW, pipH, Gravity.TOP or Gravity.END).apply {
                topMargin = (96 * density).toInt()
                marginEnd = (12 * density).toInt()
            }
            binding.cameraStage.layoutParams = params
        } else {
            binding.btnToggleSpectral.text = "Phổ 3D: TẮT"
            binding.spectralFusionView.visibility = View.GONE
            binding.cameraStage.layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT
            )
        }
    }

    private fun connectBleRadarWithPermissions() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val scanOk = ContextCompat.checkSelfPermission(this, Manifest.permission.BLUETOOTH_SCAN) == PackageManager.PERMISSION_GRANTED
            val connOk = ContextCompat.checkSelfPermission(this, Manifest.permission.BLUETOOTH_CONNECT) == PackageManager.PERMISSION_GRANTED
            if (!scanOk || !connOk) {
                blePermissionLauncher.launch(
                    arrayOf(Manifest.permission.BLUETOOTH_SCAN, Manifest.permission.BLUETOOTH_CONNECT)
                )
                return
            }
        }
        radarBleClient.startConnect()
    }

    private fun requestNeededPermissions() {
        val needed = mutableListOf<String>()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            needed.add(Manifest.permission.CAMERA)
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.ACCESS_FINE_LOCATION) != PackageManager.PERMISSION_GRANTED) {
            needed.add(Manifest.permission.ACCESS_FINE_LOCATION)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            needed.add(Manifest.permission.POST_NOTIFICATIONS)
        }
        if (needed.isNotEmpty()) {
            permissionLauncher.launch(needed.toTypedArray())
        } else {
            startCamera()
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val previewResSelector = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                .build()

            val analysisResSelector = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                .setResolutionStrategy(
                    ResolutionStrategy(
                        Size(640, 480),
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                    )
                )
                .build()

            val preview = Preview.Builder()
                .setResolutionSelector(previewResSelector)
                .build()
                .also {
                    it.setSurfaceProvider(binding.previewView.surfaceProvider)
                }

            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .setOutputImageRotationEnabled(true)
                .setResolutionSelector(analysisResSelector)
                .build()

            analysis.setAnalyzer(analysisExecutor) { imageProxy ->
                if (!isAiRunning || isVideoMode) {
                    imageProxy.close()
                    return@setAnalyzer
                }

                // Frame pacing to control battery drain and thermal throttling on phone
                val now = System.currentTimeMillis()
                val minInterval = currentFrameIntervalMs(now)
                if (now - lastAnalyzedAtMs < minInterval) {
                    imageProxy.close()
                    return@setAnalyzer
                }
                lastAnalyzedAtMs = now

                val bitmap = imageProxyToReusableBitmap(imageProxy)
                imageProxy.close()
                if (bitmap != null) {
                    val srcLbl = if (useExternalCamera) "Cam ngoài UVC" else "Camera máy"
                    processBitmapFrame(bitmap, srcLbl, fitCenterMode = false)
                }
            }

            val selector = if (useExternalCamera) {
                val extId = ExternalCameraHelper.findExternalCamera2Id(this)
                if (extId != null) {
                    ExternalCameraHelper.buildExternalSelector(extId)
                } else {
                    useExternalCamera = false
                    CameraSelector.DEFAULT_BACK_CAMERA
                }
            } else {
                CameraSelector.DEFAULT_BACK_CAMERA
            }

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this,
                    selector,
                    preview,
                    analysis
                )
            } catch (e: Exception) {
                if (useExternalCamera) {
                    useExternalCamera = false
                    try {
                        cameraProvider.unbindAll()
                        cameraProvider.bindToLifecycle(
                            this,
                            CameraSelector.DEFAULT_BACK_CAMERA,
                            preview,
                            analysis
                        )
                    } catch (_: Exception) {
                    }
                }
                Toast.makeText(this, "Không mở được camera: ${e.message}", Toast.LENGTH_SHORT).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun currentFrameIntervalMs(nowMs: Long): Long {
        if (nowMs - lastThermalCheckMs >= 4000L) {
            lastThermalCheckMs = nowMs
            isThermalHot = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager
                val status = pm?.currentThermalStatus ?: PowerManager.THERMAL_STATUS_NONE
                status >= PowerManager.THERMAL_STATUS_MODERATE
            } else {
                // Fallback for Android 8-9 devices without PowerManager thermal status API
                lastInferenceMs > 140L
            }
            detector.thermalThrottled = isThermalHot
        }
        if (isThermalHot) return 110L
        return when (detector.perfMode) {
            DetectorPerfMode.FAST_1X -> 90L
            DetectorPerfMode.AUTO_ADAPTIVE -> 55L
            DetectorPerfMode.DETAIL_2X -> 0L
        }
    }

    private fun switchToLiveCamera() {
        videoTestJob?.cancel()
        isVideoMode = false
        binding.videoFrameView.visibility = View.GONE
        binding.previewView.visibility = View.VISIBLE
        binding.tvWarningDetail.text = "Đang dùng Camera điện thoại (${detector.executionBackendLabel})"
    }

    private fun runVideoSimulation(uri: Uri) {
        videoTestJob?.cancel()
        isVideoMode = true
        isAiRunning = true
        binding.btnToggleRun.text = "Tạm dừng AI"
        binding.previewView.visibility = View.GONE
        binding.videoFrameView.visibility = View.VISIBLE
        lastSourceLabel = uri.lastPathSegment ?: "Video MP4"

        videoTestJob = lifecycleScope.launch(Dispatchers.IO) {
            val retriever = MediaMetadataRetriever()
            try {
                retriever.setDataSource(this@MainActivity, uri)
                val durationMs = retriever.extractMetadata(
                    MediaMetadataRetriever.METADATA_KEY_DURATION
                )?.toLongOrNull() ?: 0L

                var posMs = 0L
                val stepMs = 200L
                while (isActive && posMs <= durationMs) {
                    if (!isAiRunning) {
                        delay(150L)
                        continue
                    }
                    val frame = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
                        retriever.getScaledFrameAtTime(
                            posMs * 1000L,
                            MediaMetadataRetriever.OPTION_CLOSEST,
                            640,
                            480
                        )
                    } else {
                        retriever.getFrameAtTime(
                            posMs * 1000L,
                            MediaMetadataRetriever.OPTION_CLOSEST
                        )
                    }
                    if (frame != null) {
                        withContext(Dispatchers.Main) {
                            binding.videoFrameView.setImageBitmap(frame)
                        }
                        processBitmapFrame(frame, lastSourceLabel, fitCenterMode = true)
                    }
                    posMs += stepMs
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    Toast.makeText(this@MainActivity, "Lỗi đọc video: ${e.message}", Toast.LENGTH_LONG).show()
                }
            } finally {
                retriever.release()
            }
        }
    }

    private fun processBitmapFrame(bitmap: Bitmap, sourceLabel: String, fitCenterMode: Boolean) {
        lastSourceLabel = sourceLabel
        val result = detector.analyze(bitmap)
        lastInferenceMs = result.inferenceMs
        val fusion = SensorFusionEngine.fuse(
            cameraResult = result,
            hwTargets = latestHwTargets,
            hwConnected = radarBleClient.isConnected
        )

        val fusedResult = result.copy(
            overallRisk = fusion.fusedRisk,
            nearestMeters = fusion.nearestMeters ?: result.nearestMeters,
            far100mWarning = fusion.fusedRisk == RiskLevel.CAUTION &&
                (fusion.far100mWarning || result.far100mWarning) &&
                ((fusion.nearestMeters ?: result.nearestMeters ?: 100f) >= 40f)
        )
        lastResult = fusedResult
        updateSnapshotBitmap(bitmap)

        val inattention = !isVideoMode && motionMonitor.inattentionAlert
        val scenicPan = !isVideoMode && motionMonitor.scenicPan

        val saved = memoryDb.evaluateAndSave(
            bitmap = bitmap,
            sourceLabel = sourceLabel,
            result = fusedResult,
            inattention = inattention,
            scenicPan = scenicPan,
            gpsProvider = ::getBestGpsLabelCached
        )

        if (fusion.fusedRisk == RiskLevel.DANGER) {
            voiceAlerts.triggerDangerBeep()
            voiceAlerts.speakWarning("danger", "Cảnh báo vật cản quá gần", 3500L)
        } else if (fusedResult.far100mWarning && fusion.fusedRisk == RiskLevel.CAUTION) {
            val dMeters = fusedResult.nearestMeters?.toInt() ?: 100
            voiceAlerts.speakWarning("far100m", "Cảnh báo sớm phía trước có vật cản khoảng $dMeters mét", 6500L)
        } else if (fusion.fusedRisk == RiskLevel.CAUTION) {
            val dMeters = fusedResult.nearestMeters?.toInt()
            val msg = if (dMeters != null) "Chú ý phía trước có vật cản cách $dMeters mét" else "Chú ý vật cản phía trước"
            voiceAlerts.speakWarning("caution", msg, 5500L)
        } else if (inattention) {
            voiceAlerts.speakWarning("inattention", "Chú ý nhìn đường phía trước", 4500L)
        } else if (result.isFoggy) {
            voiceAlerts.speakWarning("fog", "Phía trước sương mù dày, giảm tốc độ", 10000L)
        }

        val usbStatus = getUsbStatusCached()
        val fps = if (result.inferenceMs > 0) (1000f / result.inferenceMs) else 0f
        val nearestTxt = fusedResult.nearestMeters?.let { "${"%.1f".format(it)}m" } ?: "--"
        val thermalSuffix = if (isThermalHot) " | Nóng máy!" else ""
        val gyroSuffix = if (!motionMonitor.hasGyroscope) " | NoGyro" else ""

        runOnUiThread {
            if (isFinishing || isDestroyed) return@runOnUiThread
            binding.overlayView.updateResult(fusedResult, bitmap.width, bitmap.height, fitCenterMode)
            if (isSpectralMode) {
                binding.spectralFusionView.updateFrame(bitmap, fusedResult, fusion)
            }

            val (bannerText, bannerColor) = when {
                fusion.fusedRisk == RiskLevel.DANGER ->
                    "NGUY HIỂM: VẬT CẢN GẦN ($nearestTxt)!" to Color.rgb(244, 67, 54)
                fusedResult.far100mWarning && fusion.fusedRisk == RiskLevel.CAUTION ->
                    "CẢNH BÁO SỚM 100M: PHÁT HIỆN TỪ XA ($nearestTxt)" to Color.rgb(255, 167, 38)
                fusion.fusedRisk == RiskLevel.CAUTION ->
                    "CHÚ Ý: VẬT CẢN PHÍA TRƯỚC ($nearestTxt)" to Color.rgb(255, 193, 7)
                else ->
                    "AN TOÀN: ĐƯỜNG THÔNG THOÁNG (QUÉT 100M)" to Color.rgb(76, 175, 80)
            }
            binding.tvRiskBanner.text = bannerText
            binding.tvRiskBanner.setTextColor(bannerColor)

            binding.tvTelemetry.text =
                "AI: ${result.inferenceMs}ms (${"%.0f".format(fps)}fps) | Gần: $nearestTxt | Sương: ${"%.2f".format(result.fogScore)} | $radarStatusText | $usbStatus$thermalSuffix$gyroSuffix"

            val notes = mutableListOf<String>()
            if (result.isFoggy) notes.add("Sương mù dày")
            if (inattention) notes.add("Xoay đầu quá lâu!")
            if (saved != null) notes.add("Đã lưu: ${saved.eventType}")
            binding.tvWarningDetail.text =
                if (notes.isEmpty()) "Mục tiêu: ${fusion.targets.size} • ${detector.executionBackendLabel}" else notes.joinToString(" • ")

            if (saved != null) refreshMemoryCount()
        }
    }

    private fun updateSnapshotBitmap(source: Bitmap) {
        synchronized(snapshotLock) {
            val cur = snapshotBitmap
            if (cur == null || cur.isRecycled || cur.width != source.width || cur.height != source.height) {
                cur?.recycle()
                snapshotBitmap = Bitmap.createBitmap(source.width, source.height, Bitmap.Config.ARGB_8888)
            }
            val dst = snapshotBitmap ?: return
            Canvas(dst).drawBitmap(source, 0f, 0f, null)
        }
    }

    private fun imageProxyToReusableBitmap(image: ImageProxy): Bitmap? {
        val w = image.width
        val h = image.height
        val plane = image.planes.firstOrNull() ?: return null
        val rawBmp: Bitmap

        if (image.planes.size == 1 && plane.pixelStride == 4) {
            val bmp = ensureBitmap(rgbaBitmap, w, h).also { rgbaBitmap = it }
            val buf = plane.buffer
            val rowStride = plane.rowStride
            val tightStride = w * 4
            buf.rewind()
            if (rowStride == tightStride) {
                bmp.copyPixelsFromBuffer(buf)
            } else {
                val needed = tightStride * h
                var bytes = compactRgbaBytes
                if (bytes == null || bytes.size != needed) {
                    bytes = ByteArray(needed)
                    compactRgbaBytes = bytes
                    compactRgbaBuffer = ByteBuffer.wrap(bytes)
                }
                val dstBuf = compactRgbaBuffer!!
                for (row in 0 until h) {
                    buf.position(row * rowStride)
                    buf.get(bytes, row * tightStride, tightStride)
                }
                dstBuf.rewind()
                bmp.copyPixelsFromBuffer(dstBuf)
            }
            rawBmp = bmp
        } else {
            rawBmp = image.toBitmap()
        }

        val rot = image.imageInfo.rotationDegrees
        if (rot == 0) return rawBmp

        val outW = if (rot == 90 || rot == 270) h else w
        val outH = if (rot == 90 || rot == 270) w else h
        val rotBmp = ensureBitmap(rotatedBitmap, outW, outH).also { rotatedBitmap = it }
        if (rotatedCanvas == null || rotatedCanvas?.width != outW || rotatedCanvas?.height != outH) {
            rotatedCanvas = Canvas(rotBmp)
        }
        rotateMatrix.reset()
        rotateMatrix.postTranslate(-w * 0.5f, -h * 0.5f)
        rotateMatrix.postRotate(rot.toFloat())
        rotateMatrix.postTranslate(outW * 0.5f, outH * 0.5f)
        rotatedCanvas?.drawBitmap(rawBmp, rotateMatrix, null)
        if (rawBmp !== rgbaBitmap && !rawBmp.isRecycled) rawBmp.recycle()
        return rotBmp
    }

    private fun ensureBitmap(existing: Bitmap?, w: Int, h: Int): Bitmap {
        if (existing != null && !existing.isRecycled && existing.width == w && existing.height == h) {
            return existing
        }
        existing?.recycle()
        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
    }

    private fun getUsbStatusCached(): String {
        val now = System.currentTimeMillis()
        if (now - lastUsbCheckMs < 5000L) return cachedUsbStatus
        lastUsbCheckMs = now
        cachedUsbStatus = ExternalCameraHelper.probe(this).statusLabel
        return cachedUsbStatus
    }

    @SuppressLint("MissingPermission")
    private fun getBestGpsLabelCached(): String {
        val now = System.currentTimeMillis()
        if (now - lastGpsCheckMs < 5000L) return cachedGpsLabel
        lastGpsCheckMs = now
        val hasFine = ContextCompat.checkSelfPermission(this, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
        if (!hasFine) {
            cachedGpsLabel = "GPS: Chưa cấp quyền"
            return cachedGpsLabel
        }
        val lm = getSystemService(Context.LOCATION_SERVICE) as? LocationManager ?: run {
            cachedGpsLabel = "GPS: N/A"
            return cachedGpsLabel
        }
        val loc = lm.getLastKnownLocation(LocationManager.GPS_PROVIDER)
            ?: lm.getLastKnownLocation(LocationManager.NETWORK_PROVIDER)
        cachedGpsLabel = if (loc == null) {
            "GPS: Đang dò"
        } else {
            "GPS: ${"%.4f".format(loc.latitude)}, ${"%.4f".format(loc.longitude)}"
        }
        return cachedGpsLabel
    }

    private fun loadRecallResults(query: String) {
        lifecycleScope.launch(Dispatchers.IO) {
            val items = memoryDb.searchMemories(query)
            withContext(Dispatchers.Main) {
                memoryAdapter.submitList(items)
                binding.tvRecallSummary.text = "Tìm thấy ${items.size} ký ức (gõ từ khóa: sương mù, nguy hiểm, car, person...)"
            }
        }
    }

    private fun refreshMemoryCount() {
        lifecycleScope.launch(Dispatchers.IO) {
            val count = memoryDb.countAll()
            val readySync = memoryDb.countReadyToSync()
            withContext(Dispatchers.Main) {
                binding.btnTabRecall.text = "Second Brain ($count)"
                binding.btnSyncServer.text = "Đồng bộ ($readySync)"
            }
        }
    }

    private fun showMemoryPreview(entry: MemoryEntry) {
        val file = File(entry.imagePath)
        if (!file.exists()) return
        val iv = ImageView(this).apply {
            setImageBitmap(BitmapFactory.decodeFile(file.absolutePath))
            adjustViewBounds = true
            setPadding(16, 16, 16, 16)
        }
        AlertDialog.Builder(this)
            .setTitle(entry.summaryVi)
            .setView(iv)
            .setPositiveButton("Đóng", null)
            .show()
    }

    override fun onPause() {
        super.onPause()
        motionMonitor.stop()
    }

    override fun onResume() {
        super.onResume()
        if (isAiRunning) {
            motionMonitor.start()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        videoTestJob?.cancel()
        radarBleClient.disconnect()
        motionMonitor.stop()
        voiceAlerts.release()
        detector.close()
        analysisExecutor.shutdown()
        synchronized(snapshotLock) {
            snapshotBitmap?.recycle()
            snapshotBitmap = null
        }
        rgbaBitmap?.recycle()
        rotatedBitmap?.recycle()
    }
}
