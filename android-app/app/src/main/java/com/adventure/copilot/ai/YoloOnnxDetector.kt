package com.adventure.copilot.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

enum class DetectorPerfMode(val labelVi: String) {
    AUTO_ADAPTIVE("Tự động"),
    FAST_1X("Tiết kiệm 1x"),
    DETAIL_2X("Nét xa 100m")
}

class YoloOnnxDetector(
    context: Context,
    modelAssetName: String = "yolo26n.onnx",
    defaultInputSize: Int = 320,
    private val confThreshold: Float = 0.28f,
    private val iouThreshold: Float = 0.45f
) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val inputSize: Int
    private val tensorShape: LongArray

    private var depthSession: OrtSession? = null
    private var depthInputName: String = "images"
    private var depthInputSize: Int = 256
    private var depthTensorShape: LongArray = longArrayOf(1, 3, 256, 256)
    private var depthBitmap: Bitmap? = null
    private var depthCanvas: Canvas? = null
    private var depthPixels: IntArray? = null
    private var depthFloatData: FloatArray? = null
    private var depthFloatBuffer: FloatBuffer? = null
    private var depthMapBuffer: FloatArray? = null

    private val distanceTracker = DistanceKalmanTracker()

    @Volatile var perfMode: DetectorPerfMode = DetectorPerfMode.AUTO_ADAPTIVE
    @Volatile var thermalThrottled: Boolean = false

    // Reusable pre-allocated buffers (single analyzer thread / synchronized)
    private val area: Int
    private val letterboxBitmap: Bitmap
    private val letterboxCanvas: Canvas
    private val resizePaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val srcRect = Rect()
    private val dstRect = RectF()
    private val pixelBuffer: IntArray
    private val floatData: FloatArray
    private val floatBuffer: FloatBuffer

    private val fogBitmap = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
    private val fogCanvas = Canvas(fogBitmap)
    private val fogPixels = IntArray(64 * 64)
    private val fogLum = FloatArray(64 * 64)
    private val fogSrcRect = Rect()
    private val fogDstRect = Rect(0, 0, 64, 64)

    private var frameIndex = 0
    private var lastFogScore = 0f
    private var lastSinglePassMs = 0L
    private var cachedHorizonCandidates: List<Candidate> = emptyList()
    private var cachedDeep100mCandidates: List<Candidate> = emptyList()
    private var lastAnalyzeTimeMs = 0L
    private var prevBoxHeights: List<PrevTarget> = emptyList()

    val executionBackendLabel: String
    val isUsingOtaDetector: Boolean
    val isUsingOtaDepth: Boolean
        get() = otaDepthActive

    private var otaDepthActive: Boolean = false

    init {
        val assetList = try {
            context.assets.list("")?.toSet().orEmpty()
        } catch (_: Throwable) {
            emptySet()
        }
        val resolvedAsset = when {
            modelAssetName in assetList -> modelAssetName
            "yolov8n.onnx" in assetList -> "yolov8n.onnx"
            else -> modelAssetName
        }

        val bundledModelFile = File(context.filesDir, resolvedAsset)
        val expectedSize = try {
            context.assets.openFd(resolvedAsset).length
        } catch (_: Throwable) {
            -1L
        }
        if (!bundledModelFile.exists() || bundledModelFile.length() == 0L || (expectedSize > 0L && bundledModelFile.length() != expectedSize)) {
            context.assets.open(resolvedAsset).use { input ->
                bundledModelFile.outputStream().use { output ->
                    input.copyTo(output)
                }
            }
        }

        val otaDetectorFile = resolveOtaModelFile(context.filesDir, "yolov8n.onnx")
            ?: resolveOtaModelFile(context.filesDir, resolvedAsset)
        val cpuCores = Runtime.getRuntime().availableProcessors().coerceIn(2, 8)
        val intraThreads = (cpuCores / 2).coerceIn(2, 4)

        var backend: String
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(intraThreads)
            setInterOpNumThreads(1)
            setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setMemoryPatternOptimization(true)
            setCPUArenaAllocator(true)
            try {
                // Prevent ORT worker threads from busy-spinning between camera frames (saves battery & heat)
                addConfigEntry("session.intra_op.allow_spinning", "0")
            } catch (_: Throwable) {
            }
            try {
                addXnnpack(mapOf("intra_op_num_threads" to intraThreads.toString()))
                backend = "XNNPACK-${intraThreads}T"
            } catch (_: Throwable) {
                backend = "CPU-${intraThreads}T"
            }
        }
        executionBackendLabel = backend

        var activeSession: OrtSession? = null
        var usedOtaDet = false
        if (otaDetectorFile != null) {
            try {
                activeSession = env.createSession(otaDetectorFile.absolutePath, opts)
                usedOtaDet = true
            } catch (_: Throwable) {
                otaDetectorFile.delete()
            }
        }
        session = activeSession ?: env.createSession(bundledModelFile.absolutePath, opts)
        isUsingOtaDetector = usedOtaDet
        inputName = session.inputNames.first()

        val inferredSize = ((session.inputInfo[inputName]?.info as? TensorInfo)?.shape?.getOrNull(2)?.toInt()
            ?: defaultInputSize).let { if (it in 160..1280) it else defaultInputSize }
        inputSize = inferredSize
        tensorShape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
        area = inputSize * inputSize
        letterboxBitmap = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
        letterboxCanvas = Canvas(letterboxBitmap)
        pixelBuffer = IntArray(area)
        floatData = FloatArray(3 * area)
        floatBuffer = FloatBuffer.wrap(floatData)

        initOptionalDepthSession(context, assetList, intraThreads)
    }

    private fun initOptionalDepthSession(
        context: Context,
        assetList: Set<String>,
        intraThreads: Int
    ) {
        val otaDepthFile = resolveOtaModelFile(context.filesDir, DEPTH_ASSET_NAME)
        if (otaDepthFile == null && DEPTH_ASSET_NAME !in assetList) return
        try {
            val bundledDepthFile = File(context.filesDir, DEPTH_ASSET_NAME)
            if (DEPTH_ASSET_NAME in assetList) {
                val expectedSize = try {
                    context.assets.openFd(DEPTH_ASSET_NAME).length
                } catch (_: Throwable) {
                    -1L
                }
                if (!bundledDepthFile.exists() || bundledDepthFile.length() == 0L || (expectedSize > 0L && bundledDepthFile.length() != expectedSize)) {
                    context.assets.open(DEPTH_ASSET_NAME).use { input ->
                        bundledDepthFile.outputStream().use { output ->
                            input.copyTo(output)
                        }
                    }
                }
            }
            val depthOpts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(intraThreads)
                setInterOpNumThreads(1)
                setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setMemoryPatternOptimization(true)
                setCPUArenaAllocator(true)
                try {
                    addConfigEntry("session.intra_op.allow_spinning", "0")
                } catch (_: Throwable) {
                }
                try {
                    addXnnpack(mapOf("intra_op_num_threads" to intraThreads.toString()))
                } catch (_: Throwable) {
                }
            }
            var dSession: OrtSession? = null
            var usedOtaDepth = false
            if (otaDepthFile != null) {
                try {
                    dSession = env.createSession(otaDepthFile.absolutePath, depthOpts)
                    usedOtaDepth = true
                } catch (_: Throwable) {
                    otaDepthFile.delete()
                }
            }
            if (dSession == null && bundledDepthFile.exists()) {
                dSession = env.createSession(bundledDepthFile.absolutePath, depthOpts)
            }
            val finalDepthSession = dSession ?: return
            otaDepthActive = usedOtaDepth
            val dInName = finalDepthSession.inputNames.first()
            val inferredDepthSize = ((finalDepthSession.inputInfo[dInName]?.info as? TensorInfo)?.shape?.getOrNull(2)?.toInt()
                ?: 256).let { if (it in 128..640) it else 256 }
            val dArea = inferredDepthSize * inferredDepthSize

            depthSession = finalDepthSession
            depthInputName = dInName
            depthInputSize = inferredDepthSize
            depthTensorShape = longArrayOf(1, 3, inferredDepthSize.toLong(), inferredDepthSize.toLong())
            depthBitmap = Bitmap.createBitmap(inferredDepthSize, inferredDepthSize, Bitmap.Config.ARGB_8888)
            depthCanvas = Canvas(depthBitmap!!)
            depthPixels = IntArray(dArea)
            depthFloatData = FloatArray(3 * dArea)
            depthFloatBuffer = FloatBuffer.wrap(depthFloatData!!)
            depthMapBuffer = FloatArray(dArea)
        } catch (_: Throwable) {
            try {
                depthSession?.close()
            } catch (_: Throwable) {
            }
            depthSession = null
            depthBitmap?.recycle()
            depthBitmap = null
            depthCanvas = null
            depthPixels = null
            depthFloatData = null
            depthFloatBuffer = null
            depthMapBuffer = null
        }
    }

    @Synchronized
    fun analyze(
        bitmap: Bitmap,
        dtSecOverride: Float? = null,
        baseFocalNorm: Float = 0.85f
    ): AnalysisResult {
        val t0 = System.currentTimeMillis()
        frameIndex++

        // Fog density changes slowly; sample every 4th frame to cut CPU work
        if (frameIndex == 1 || frameIndex % 4 == 0) {
            lastFogScore = SafetyCorridorEvaluator.computeFogScoreFast(
                bitmap, fogBitmap, fogCanvas, fogPixels, fogLum, fogSrcRect, fogDstRect
            )
        }
        val fogScore = lastFogScore
        val isFoggy = fogScore >= 0.45f

        val rawCandidates = mutableListOf<Candidate>()
        val tPass0 = System.currentTimeMillis()
        rawCandidates.addAll(
            detectRegion(
                bitmap = bitmap,
                cropX = 0,
                cropY = 0,
                cropW = bitmap.width,
                cropH = bitmap.height,
                scoreThresh = confThreshold,
                fogEnhance = isFoggy
            )
        )
        lastSinglePassMs = System.currentTimeMillis() - tPass0

        val canZoom = bitmap.width >= 240 && bitmap.height >= 240
        val runMidHorizon = canZoom && when (perfMode) {
            DetectorPerfMode.FAST_1X -> false
            DetectorPerfMode.DETAIL_2X -> !thermalThrottled || (frameIndex % 2 == 0)
            DetectorPerfMode.AUTO_ADAPTIVE -> !thermalThrottled && (lastSinglePassMs <= 75L) && (frameIndex % 2 == 0)
        }
        val runDeep100m = canZoom && when (perfMode) {
            DetectorPerfMode.FAST_1X -> false
            DetectorPerfMode.DETAIL_2X -> !thermalThrottled || (frameIndex % 2 == 1)
            DetectorPerfMode.AUTO_ADAPTIVE -> !thermalThrottled && (lastSinglePassMs <= 75L) && (frameIndex % 2 == 1)
        }

        if (runMidHorizon) {
            val hx0 = (bitmap.width * 0.06f).toInt()
            val hy0 = (bitmap.height * 0.16f).toInt()
            val hw = (bitmap.width * 0.88f).toInt().coerceAtLeast(1)
            val hh = (bitmap.height * 0.50f).toInt().coerceAtLeast(1)
            val horizon = detectRegion(
                bitmap = bitmap,
                cropX = hx0,
                cropY = hy0,
                cropW = hw,
                cropH = hh,
                scoreThresh = max(0.20f, confThreshold - 0.06f),
                fogEnhance = isFoggy
            ).filterNot { cand ->
                isCropEdgeClipped(cand.normRect, hx0, hy0, hw, hh, bitmap.width, bitmap.height)
            }
            cachedHorizonCandidates = horizon
            rawCandidates.addAll(horizon)
        } else if (perfMode != DetectorPerfMode.FAST_1X && cachedHorizonCandidates.isNotEmpty() && !thermalThrottled) {
            rawCandidates.addAll(cachedHorizonCandidates)
            cachedHorizonCandidates = emptyList()
        } else {
            cachedHorizonCandidates = emptyList()
        }

        if (runDeep100m) {
            val dx0 = (bitmap.width * 0.24f).toInt()
            val dy0 = (bitmap.height * 0.18f).toInt()
            val dw = (bitmap.width * 0.52f).toInt().coerceAtLeast(1)
            val dh = (bitmap.height * 0.30f).toInt().coerceAtLeast(1)
            val deep = detectRegion(
                bitmap = bitmap,
                cropX = dx0,
                cropY = dy0,
                cropW = dw,
                cropH = dh,
                scoreThresh = max(0.16f, confThreshold - 0.11f),
                fogEnhance = isFoggy
            ).filter { cand ->
                val bw = cand.normRect.width()
                val bh = cand.normRect.height()
                bh in 0.008f..0.32f && bw <= 0.35f &&
                    !isCropEdgeClipped(cand.normRect, dx0, dy0, dw, dh, bitmap.width, bitmap.height)
            }
            cachedDeep100mCandidates = deep
            rawCandidates.addAll(deep)
        } else if (perfMode != DetectorPerfMode.FAST_1X && cachedDeep100mCandidates.isNotEmpty() && !thermalThrottled) {
            rawCandidates.addAll(cachedDeep100mCandidates)
            cachedDeep100mCandidates = emptyList()
        } else {
            cachedDeep100mCandidates = emptyList()
        }

        val dtSec = dtSecOverride?.coerceIn(0.02f, 2.0f) ?: if (lastAnalyzeTimeMs > 0L) {
            ((t0 - lastAnalyzeTimeMs).coerceIn(20L, 1000L)) / 1000f
        } else {
            0.1f
        }
        lastAnalyzeTimeMs = t0

        val kept = applyNms(rawCandidates)
        val activeDepthMap = if (depthSession != null && !thermalThrottled && (frameIndex == 1 || frameIndex % 2 == 0)) {
            runDepthPass(bitmap)
        } else {
            null
        }

        // Calibrate low-res yolo26n_depth scale online against unclipped geometric anchors
        if (activeDepthMap != null && kept.isNotEmpty()) {
            val scaleSamples = ArrayList<Pair<Float, Float>>(kept.size)
            for (cand in kept) {
                if (cand.confidence < 0.45f) continue
                val lbl = SafetyCorridorEvaluator.labelForClassId(cand.clsId)
                if (SafetyCorridorEvaluator.isEgoMountBox(lbl, cand.normRect)) continue
                val r = cand.normRect
                if (r.top <= 0.03f || r.bottom >= 0.95f || r.height() <= 0.02f || r.width() <= 0.015f) continue
                val realH = SafetyCorridorEvaluator.REAL_HEIGHT_METERS[lbl] ?: 1.50f
                val realW = SafetyCorridorEvaluator.REAL_WIDTH_METERS[lbl] ?: 0.85f
                if ((r.width() / max(r.height(), 1e-4f)) > 1.45f * (realW / max(realH, 0.1f))) continue
                val geoOnly = DistanceEstimator.estimateBoxDistance(
                    label = lbl,
                    left = r.left,
                    top = r.top,
                    right = r.right,
                    bottom = r.bottom,
                    frameWidth = bitmap.width,
                    frameHeight = bitmap.height,
                    conf = cand.confidence,
                    neuralDepthM = null,
                    baseFocalNorm = baseFocalNorm
                )
                if (geoOnly.geoDistanceM in 3.5f..22.0f) {
                    val rawD = DistanceEstimator.sampleDirectDepthMap(
                        depthMap = activeDepthMap,
                        depthW = depthInputSize,
                        depthH = depthInputSize,
                        normLeft = r.left,
                        normTop = r.top,
                        normRight = r.right,
                        normBottom = r.bottom
                    )
                    if (rawD != null && rawD in 1.2f..30.0f) {
                        scaleSamples.add(geoOnly.geoDistanceM to rawD)
                    }
                }
            }
            if (scaleSamples.isNotEmpty()) {
                DistanceEstimator.calibrateYoloDepthScale(scaleSamples)
            }
        }
        val depthScaleCal = DistanceEstimator.currentDepthScale()

        val validItems = ArrayList<PreparedDetection>(kept.size)
        val trackInputs = ArrayList<TrackInput>(kept.size)
        val currTargets = ArrayList<PrevTarget>(kept.size)

        for (cand in kept) {
            val label = SafetyCorridorEvaluator.labelForClassId(cand.clsId)
            if (SafetyCorridorEvaluator.isEgoMountBox(label, cand.normRect)) {
                continue
            }
            val cxNorm = cand.normRect.centerX()
            val hRatio = cand.normRect.height()
            var loomingRate = 0f
            if (SafetyCorridorEvaluator.isHazardLabel(label)) {
                currTargets.add(PrevTarget(label, cxNorm, hRatio))
                val prevMatch = prevBoxHeights
                    .filter { DistanceEstimator.isSameOrSynonymGroup(it.label, label) && abs(it.cxNorm - cxNorm) <= 0.12f }
                    .maxOfOrNull { it.hRatio }
                if (prevMatch != null) {
                    loomingRate = (hRatio - prevMatch) / dtSec
                }
            }

            val neuralDepthM = if (activeDepthMap != null) {
                DistanceEstimator.sampleDirectDepthMap(
                    depthMap = activeDepthMap,
                    depthW = depthInputSize,
                    depthH = depthInputSize,
                    normLeft = cand.normRect.left,
                    normTop = cand.normRect.top,
                    normRight = cand.normRect.right,
                    normBottom = cand.normRect.bottom
                )?.let { (it * depthScaleCal).coerceIn(1.5f, 40.0f) }
            } else {
                null
            }

            val distResult = DistanceEstimator.estimateBoxDistance(
                label = label,
                left = cand.normRect.left,
                top = cand.normRect.top,
                right = cand.normRect.right,
                bottom = cand.normRect.bottom,
                frameWidth = bitmap.width,
                frameHeight = bitmap.height,
                conf = cand.confidence,
                neuralDepthM = neuralDepthM,
                baseFocalNorm = baseFocalNorm
            )

            validItems.add(PreparedDetection(cand, label, loomingRate))
            trackInputs.add(
                TrackInput(
                    label = label,
                    left = cand.normRect.left,
                    top = cand.normRect.top,
                    right = cand.normRect.right,
                    bottom = cand.normRect.bottom,
                    conf = cand.confidence,
                    distanceResult = distResult
                )
            )
        }

        val trackedDistances = distanceTracker.updateBatch(trackInputs, dtSec)

        var overallRisk = RiskLevel.SAFE
        var nearestMeters: Float? = null
        var hasCloserCaution = false
        var hasFar100mCaution = false
        val detections = ArrayList<DetectionBox>(validItems.size)

        for (i in validItems.indices) {
            val item = validItems[i]
            val tracked = trackedDistances[i]
            val outcome = SafetyCorridorEvaluator.evaluateRiskDetailed(
                label = item.label,
                normRect = item.cand.normRect,
                loomingRate = item.loomingRate,
                overrideDistanceMeters = tracked.smoothedDistM
            )
            if (outcome.risk.priority > overallRisk.priority) {
                overallRisk = outcome.risk
            }
            if (outcome.risk == RiskLevel.CAUTION) {
                if (outcome.isFar100m) {
                    hasFar100mCaution = true
                } else {
                    hasCloserCaution = true
                }
            }
            if (SafetyCorridorEvaluator.isHazardLabel(item.label) && outcome.inCorridor) {
                val prevMin = nearestMeters
                if (prevMin == null || outcome.distanceMeters < prevMin) {
                    nearestMeters = outcome.distanceMeters
                }
            }
            detections.add(
                DetectionBox(
                    label = item.label,
                    confidence = item.cand.confidence,
                    normRect = item.cand.normRect,
                    risk = outcome.risk,
                    inCorridor = outcome.inCorridor,
                    distanceMeters = outcome.distanceMeters,
                    relativeSpeedMps = tracked.relSpeedMps,
                    distanceSource = tracked.source
                )
            )
        }
        prevBoxHeights = currTargets
        val far100mWarning = overallRisk == RiskLevel.CAUTION &&
            hasFar100mCaution && !hasCloserCaution &&
            (nearestMeters == null || nearestMeters >= 40f)

        val elapsed = System.currentTimeMillis() - t0
        return AnalysisResult(
            overallRisk = overallRisk,
            fogScore = fogScore,
            isFoggy = isFoggy,
            detections = detections,
            inferenceMs = elapsed,
            nearestMeters = nearestMeters,
            far100mWarning = far100mWarning,
            depthMap = activeDepthMap?.copyOf(),
            depthWidth = if (activeDepthMap != null) depthInputSize else 0,
            depthHeight = if (activeDepthMap != null) depthInputSize else 0
        )
    }

    private fun isCropEdgeClipped(
        normRect: RectF,
        cropX: Int,
        cropY: Int,
        cropW: Int,
        cropH: Int,
        fullW: Int,
        fullH: Int,
        marginPx: Float = 3f
    ): Boolean {
        if (fullW <= 0 || fullH <= 0) return false
        val x1 = normRect.left * fullW
        val y1 = normRect.top * fullH
        val x2 = normRect.right * fullW
        val y2 = normRect.bottom * fullH
        val touchesLeft = cropX > 0 && x1 <= cropX + marginPx
        val touchesTop = cropY > 0 && y1 <= cropY + marginPx
        val touchesRight = (cropX + cropW) < fullW && x2 >= (cropX + cropW - marginPx)
        val touchesBottom = (cropY + cropH) < fullH && y2 >= (cropY + cropH - marginPx)
        return touchesLeft || touchesTop || touchesRight || touchesBottom
    }

    private fun detectRegion(
        bitmap: Bitmap,
        cropX: Int,
        cropY: Int,
        cropW: Int,
        cropH: Int,
        scoreThresh: Float,
        fogEnhance: Boolean = false
    ): List<Candidate> {
        val fullW = bitmap.width.toFloat()
        val fullH = bitmap.height.toFloat()
        val srcW = cropW.toFloat()
        val srcH = cropH.toFloat()
        val offsetXNorm = cropX / fullW
        val offsetYNorm = cropY / fullH
        val scaleXNorm = srcW / fullW
        val scaleYNorm = srcH / fullH

        val scale = min(inputSize / srcW, inputSize / srcH)
        val scaledW = (srcW * scale).coerceAtLeast(1f)
        val scaledH = (srcH * scale).coerceAtLeast(1f)
        val padX = (inputSize - scaledW) / 2f
        val padY = (inputSize - scaledH) / 2f

        // Direct crop+resize into pre-allocated letterboxBitmap (zero intermediate Bitmap allocation)
        letterboxCanvas.drawColor(LETTERBOX_BG)
        srcRect.set(cropX, cropY, cropX + cropW, cropY + cropH)
        dstRect.set(padX, padY, padX + scaledW, padY + scaledH)
        letterboxCanvas.drawBitmap(bitmap, srcRect, dstRect, resizePaint)

        letterboxBitmap.getPixels(pixelBuffer, 0, inputSize, 0, 0, inputSize, inputSize)

        val inv255 = INV_255
        val planeG = area
        val planeB = 2 * area
        if (fogEnhance) {
            // Zero-allocation contrast stretch in normalized RGB space to pierce fog
            for (i in 0 until area) {
                val p = pixelBuffer[i]
                val r = (((p shr 16) and 0xFF) * inv255 - 0.12f) * 1.32f
                val g = (((p shr 8) and 0xFF) * inv255 - 0.12f) * 1.32f
                val b = ((p and 0xFF) * inv255 - 0.12f) * 1.32f
                floatData[i] = r.coerceIn(0f, 1f)
                floatData[planeG + i] = g.coerceIn(0f, 1f)
                floatData[planeB + i] = b.coerceIn(0f, 1f)
            }
        } else {
            for (i in 0 until area) {
                val p = pixelBuffer[i]
                floatData[i] = ((p shr 16) and 0xFF) * inv255
                floatData[planeG + i] = ((p shr 8) and 0xFF) * inv255
                floatData[planeB + i] = (p and 0xFF) * inv255
            }
        }
        floatBuffer.rewind()

        val rawCandidates = mutableListOf<Candidate>()
        val targetIds = SafetyCorridorEvaluator.TARGET_CLASS_IDS

        OnnxTensor.createTensor(env, floatBuffer, tensorShape).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { results ->
                @Suppress("UNCHECKED_CAST")
                val output = results[0].value as Array<Array<FloatArray>>
                val matrix = output[0]
                if (matrix.isNotEmpty() && matrix[0].size == 6 && matrix.size >= 10) {
                    // End-to-end NMS-free format: [1, numDets, 6] = [x1, y1, x2, y2, score, clsId]
                    val targetSet = targetIds.toHashSet()
                    for (row in matrix) {
                        val score = row[4]
                        val clsId = row[5].toInt()
                        if (score < scoreThresh || clsId !in targetSet) continue
                        val lx1 = ((row[0] - padX) / scale).coerceIn(0f, srcW) / srcW
                        val ly1 = ((row[1] - padY) / scale).coerceIn(0f, srcH) / srcH
                        val lx2 = ((row[2] - padX) / scale).coerceIn(0f, srcW) / srcW
                        val ly2 = ((row[3] - padY) / scale).coerceIn(0f, srcH) / srcH
                        val x1 = (offsetXNorm + lx1 * scaleXNorm).coerceIn(0f, 1f)
                        val y1 = (offsetYNorm + ly1 * scaleYNorm).coerceIn(0f, 1f)
                        val x2 = (offsetXNorm + lx2 * scaleXNorm).coerceIn(0f, 1f)
                        val y2 = (offsetYNorm + ly2 * scaleYNorm).coerceIn(0f, 1f)
                        if (x2 > x1 && y2 > y1) {
                            rawCandidates.add(Candidate(clsId, score, RectF(x1, y1, x2, y2)))
                        }
                    }
                } else {
                    // Standard anchor format: [1, 4 + numClasses, numAnchors]
                    val rowCx = matrix[0]
                    val rowCy = matrix[1]
                    val rowW = matrix[2]
                    val rowH = matrix[3]
                    val numAnchors = rowCx.size
                    val numClasses = matrix.size - 4

                    for (a in 0 until numAnchors) {
                        var bestCls = -1
                        var bestScore = scoreThresh
                        for (idx in targetIds.indices) {
                            val c = targetIds[idx]
                            if (c >= numClasses) break
                            val s = matrix[4 + c][a]
                            if (s > bestScore) {
                                bestScore = s
                                bestCls = c
                            }
                        }
                        if (bestCls == -1) continue

                        val cx = rowCx[a]
                        val cy = rowCy[a]
                        val w = rowW[a]
                        val h = rowH[a]
                        val halfW = w * 0.5f
                        val halfH = h * 0.5f

                        val lx1 = ((cx - halfW - padX) / scale).coerceIn(0f, srcW) / srcW
                        val ly1 = ((cy - halfH - padY) / scale).coerceIn(0f, srcH) / srcH
                        val lx2 = ((cx + halfW - padX) / scale).coerceIn(0f, srcW) / srcW
                        val ly2 = ((cy + halfH - padY) / scale).coerceIn(0f, srcH) / srcH

                        val x1 = (offsetXNorm + lx1 * scaleXNorm).coerceIn(0f, 1f)
                        val y1 = (offsetYNorm + ly1 * scaleYNorm).coerceIn(0f, 1f)
                        val x2 = (offsetXNorm + lx2 * scaleXNorm).coerceIn(0f, 1f)
                        val y2 = (offsetYNorm + ly2 * scaleYNorm).coerceIn(0f, 1f)

                        if (x2 > x1 && y2 > y1) {
                            rawCandidates.add(
                                Candidate(
                                    clsId = bestCls,
                                    confidence = bestScore,
                                    normRect = RectF(x1, y1, x2, y2)
                                )
                            )
                        }
                    }
                }
            }
        }
        return rawCandidates
    }

    private fun runDepthPass(bitmap: Bitmap): FloatArray? {
        val dSession = depthSession ?: return null
        val dCanvas = depthCanvas ?: return null
        val dBitmap = depthBitmap ?: return null
        val dPixels = depthPixels ?: return null
        val dFloat = depthFloatData ?: return null
        val dBuf = depthFloatBuffer ?: return null
        val outMap = depthMapBuffer ?: return null

        // Ultralytics DepthPredictor uses scale_fill=True (direct stretch-resize, no gray letterbox bars)
        srcRect.set(0, 0, bitmap.width, bitmap.height)
        dstRect.set(0f, 0f, depthInputSize.toFloat(), depthInputSize.toFloat())
        dCanvas.drawBitmap(bitmap, srcRect, dstRect, resizePaint)
        dBitmap.getPixels(dPixels, 0, depthInputSize, 0, 0, depthInputSize, depthInputSize)

        val dArea = depthInputSize * depthInputSize
        val planeG = dArea
        val planeB = 2 * dArea
        val inv255 = INV_255
        for (i in 0 until dArea) {
            val p = dPixels[i]
            dFloat[i] = ((p shr 16) and 0xFF) * inv255
            dFloat[planeG + i] = ((p shr 8) and 0xFF) * inv255
            dFloat[planeB + i] = (p and 0xFF) * inv255
        }
        dBuf.rewind()

        return try {
            OnnxTensor.createTensor(env, dBuf, depthTensorShape).use { tensor ->
                dSession.run(mapOf(depthInputName to tensor)).use { results ->
                    val outTensor = results[0] as? OnnxTensor
                    val fb = outTensor?.floatBuffer
                    if (fb != null && fb.remaining() >= dArea) {
                        fb.get(outMap, 0, dArea)
                        return outMap
                    }
                    when (val v = results[0].value) {
                        is Array<*> -> {
                            val first = v.firstOrNull()
                            if (first is Array<*>) {
                                val sub = first.firstOrNull()
                                if (sub is Array<*>) {
                                    // [1, 1, H, W]
                                    @Suppress("UNCHECKED_CAST")
                                    val grid = sub as Array<FloatArray>
                                    var off = 0
                                    for (row in grid) {
                                        val copyLen = min(row.size, outMap.size - off)
                                        if (copyLen <= 0) break
                                        System.arraycopy(row, 0, outMap, off, copyLen)
                                        off += copyLen
                                    }
                                    return outMap
                                } else if (sub is FloatArray) {
                                    // [1, H, W]
                                    @Suppress("UNCHECKED_CAST")
                                    val grid = first as Array<FloatArray>
                                    var off = 0
                                    for (row in grid) {
                                        val copyLen = min(row.size, outMap.size - off)
                                        if (copyLen <= 0) break
                                        System.arraycopy(row, 0, outMap, off, copyLen)
                                        off += copyLen
                                    }
                                    return outMap
                                }
                            }
                        }
                    }
                    null
                }
            }
        } catch (_: Throwable) {
            null
        }
    }

    private fun applyNms(candidates: List<Candidate>): List<Candidate> {
        if (candidates.size <= 1) return candidates
        val sorted = candidates.sortedByDescending { it.confidence }.toMutableList()
        val selected = ArrayList<Candidate>(sorted.size)
        while (sorted.isNotEmpty()) {
            val first = sorted.removeAt(0)
            selected.add(first)
            val firstLabel = SafetyCorridorEvaluator.labelForClassId(first.clsId)
            val iter = sorted.iterator()
            while (iter.hasNext()) {
                val next = iter.next()
                val nextLabel = SafetyCorridorEvaluator.labelForClassId(next.clsId)
                if (DistanceEstimator.shouldSuppressCrossClass(
                        firstLabel, first.normRect.left, first.normRect.top, first.normRect.right, first.normRect.bottom,
                        nextLabel, next.normRect.left, next.normRect.top, next.normRect.right, next.normRect.bottom,
                        iouThreshold
                    )
                ) {
                    iter.remove()
                }
            }
        }
        return selected
    }

    @Synchronized
    override fun close() {
        session.close()
        try {
            depthSession?.close()
        } catch (_: Throwable) {
        }
        depthSession = null
        if (!letterboxBitmap.isRecycled) letterboxBitmap.recycle()
        if (!fogBitmap.isRecycled) fogBitmap.recycle()
        depthBitmap?.let { if (!it.isRecycled) it.recycle() }
        depthBitmap = null
        distanceTracker.reset()
    }

    private data class Candidate(
        val clsId: Int,
        val confidence: Float,
        val normRect: RectF
    )

    private data class PreparedDetection(
        val cand: Candidate,
        val label: String,
        val loomingRate: Float
    )

    private data class PrevTarget(
        val label: String,
        val cxNorm: Float,
        val hRatio: Float
    )

    companion object {
        const val DEPTH_ASSET_NAME = "yolo26n_depth.onnx"
        const val OTA_DIR_NAME = "ota_models"
        private const val LETTERBOX_BG = 0xFF727272.toInt()
        private const val INV_255 = 1f / 255f

        fun otaModelsDir(filesDir: File): File = File(filesDir, OTA_DIR_NAME)

        fun resolveOtaModelFile(filesDir: File, fileName: String): File? {
            val cleanName = File(fileName).name
            if (cleanName.isBlank()) return null
            val candidate = File(otaModelsDir(filesDir), cleanName)
            return if (candidate.isFile && candidate.length() > 0L) candidate else null
        }

        fun clearOtaModels(filesDir: File): Int {
            val dir = otaModelsDir(filesDir)
            if (!dir.isDirectory) return 0
            var removed = 0
            dir.listFiles()?.forEach { f ->
                if (f.isFile && f.delete()) removed++
            }
            return removed
        }
    }
}
