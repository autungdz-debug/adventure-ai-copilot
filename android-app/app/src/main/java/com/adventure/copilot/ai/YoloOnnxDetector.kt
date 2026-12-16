package com.adventure.copilot.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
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
    modelAssetName: String = "yolov8n.onnx",
    private val inputSize: Int = 320,
    private val confThreshold: Float = 0.28f,
    private val iouThreshold: Float = 0.45f
) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val tensorShape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())

    @Volatile var perfMode: DetectorPerfMode = DetectorPerfMode.AUTO_ADAPTIVE
    @Volatile var thermalThrottled: Boolean = false

    // Reusable pre-allocated buffers (single analyzer thread / synchronized)
    private val area = inputSize * inputSize
    private val letterboxBitmap = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
    private val letterboxCanvas = Canvas(letterboxBitmap)
    private val resizePaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val srcRect = Rect()
    private val dstRect = RectF()
    private val pixelBuffer = IntArray(area)
    private val floatData = FloatArray(3 * area)
    private val floatBuffer: FloatBuffer = FloatBuffer.wrap(floatData)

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

    init {
        val modelFile = File(context.filesDir, modelAssetName)
        val expectedSize = try {
            context.assets.openFd(modelAssetName).length
        } catch (_: Throwable) {
            -1L
        }
        if (!modelFile.exists() || modelFile.length() == 0L || (expectedSize > 0L && modelFile.length() != expectedSize)) {
            context.assets.open(modelAssetName).use { input ->
                modelFile.outputStream().use { output ->
                    input.copyTo(output)
                }
            }
        }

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
        session = env.createSession(modelFile.absolutePath, opts)
        inputName = session.inputNames.first()
    }

    @Synchronized
    fun analyze(bitmap: Bitmap): AnalysisResult {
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
            )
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
                bh in 0.008f..0.32f && bw <= 0.35f
            }
            cachedDeep100mCandidates = deep
            rawCandidates.addAll(deep)
        } else if (perfMode != DetectorPerfMode.FAST_1X && cachedDeep100mCandidates.isNotEmpty() && !thermalThrottled) {
            rawCandidates.addAll(cachedDeep100mCandidates)
            cachedDeep100mCandidates = emptyList()
        } else {
            cachedDeep100mCandidates = emptyList()
        }

        val dtSec = if (lastAnalyzeTimeMs > 0L) {
            ((t0 - lastAnalyzeTimeMs).coerceIn(20L, 1000L)) / 1000f
        } else {
            0.1f
        }
        lastAnalyzeTimeMs = t0

        val kept = applyNms(rawCandidates)
        var overallRisk = RiskLevel.SAFE
        var nearestMeters: Float? = null
        var hasCloserCaution = false
        var hasFar100mCaution = false
        val detections = ArrayList<DetectionBox>(kept.size)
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
                    .filter { it.label == label && abs(it.cxNorm - cxNorm) <= 0.12f }
                    .maxOfOrNull { it.hRatio }
                if (prevMatch != null) {
                    loomingRate = (hRatio - prevMatch) / dtSec
                }
            }

            val outcome = SafetyCorridorEvaluator.evaluateRiskDetailed(label, cand.normRect, loomingRate)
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
            if (SafetyCorridorEvaluator.isHazardLabel(label) && outcome.inCorridor) {
                val prevMin = nearestMeters
                if (prevMin == null || outcome.distanceMeters < prevMin) {
                    nearestMeters = outcome.distanceMeters
                }
            }
            detections.add(
                DetectionBox(
                    label = label,
                    confidence = cand.confidence,
                    normRect = cand.normRect,
                    risk = outcome.risk,
                    inCorridor = outcome.inCorridor,
                    distanceMeters = outcome.distanceMeters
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
            far100mWarning = far100mWarning
        )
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
                val matrix = output[0] // [4 + numClasses, numAnchors]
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
        return rawCandidates
    }

    private fun applyNms(candidates: List<Candidate>): List<Candidate> {
        if (candidates.size <= 1) return candidates
        val sorted = candidates.sortedByDescending { it.confidence }.toMutableList()
        val selected = ArrayList<Candidate>(sorted.size)
        while (sorted.isNotEmpty()) {
            val first = sorted.removeAt(0)
            selected.add(first)
            val iter = sorted.iterator()
            while (iter.hasNext()) {
                val next = iter.next()
                if (next.clsId == first.clsId && iou(first.normRect, next.normRect) > iouThreshold) {
                    iter.remove()
                }
            }
        }
        return selected
    }

    private fun iou(a: RectF, b: RectF): Float {
        val interLeft = max(a.left, b.left)
        val interTop = max(a.top, b.top)
        val interRight = min(a.right, b.right)
        val interBottom = min(a.bottom, b.bottom)
        val interArea = max(0f, interRight - interLeft) * max(0f, interBottom - interTop)
        val unionArea = (a.width() * a.height()) + (b.width() * b.height()) - interArea
        return if (unionArea <= 0f) 0f else interArea / unionArea
    }

    @Synchronized
    override fun close() {
        session.close()
        if (!letterboxBitmap.isRecycled) letterboxBitmap.recycle()
        if (!fogBitmap.isRecycled) fogBitmap.recycle()
    }

    private data class Candidate(
        val clsId: Int,
        val confidence: Float,
        val normRect: RectF
    )

    private data class PrevTarget(
        val label: String,
        val cxNorm: Float,
        val hRatio: Float
    )

    private companion object {
        val LETTERBOX_BG = Color.rgb(114, 114, 114)
        const val INV_255 = 1f / 255f
    }
}
