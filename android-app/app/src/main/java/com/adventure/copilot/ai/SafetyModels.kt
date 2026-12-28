package com.adventure.copilot.ai

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Rect
import android.graphics.RectF
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

enum class RiskLevel(val priority: Int, val labelVi: String) {
    SAFE(0, "AN TOÀN"),
    CAUTION(1, "CHÚ Ý"),
    DANGER(2, "NGUY HIỂM")
}

data class DetectionBox(
    val label: String,
    val confidence: Float,
    /** Normalized [0..1] coordinates relative to analyzed frame */
    val normRect: RectF,
    val risk: RiskLevel,
    val inCorridor: Boolean,
    val distanceMeters: Float = 0f,
    val relativeSpeedMps: Float = 0f,
    val distanceSource: String = "GEO_CAL"
)

data class AnalysisResult(
    val overallRisk: RiskLevel,
    val fogScore: Float,
    val isFoggy: Boolean,
    val detections: List<DetectionBox>,
    val inferenceMs: Long,
    val nearestMeters: Float? = null,
    val far100mWarning: Boolean = false,
    val depthMap: FloatArray? = null,
    val depthWidth: Int = 0,
    val depthHeight: Int = 0
)

object SafetyCorridorEvaluator {
    val TARGET_CLASSES: Map<Int, String> = mapOf(
        0 to "person",
        1 to "bicycle",
        2 to "car",
        3 to "motorcycle",
        5 to "bus",
        7 to "truck",
        9 to "traffic light",
        11 to "stop sign",
        15 to "cat",
        16 to "dog",
        17 to "horse",
        18 to "sheep",
        19 to "cow",
        80 to "road_obstacle"
    )

    val TARGET_CLASS_IDS: IntArray = TARGET_CLASSES.keys.sorted().toIntArray()

    private val TARGET_LABELS_BY_ID: Array<String?> = Array((TARGET_CLASS_IDS.maxOrNull() ?: 0) + 1) { id ->
        TARGET_CLASSES[id]
    }

    fun labelForClassId(clsId: Int): String =
        if (clsId in TARGET_LABELS_BY_ID.indices) TARGET_LABELS_BY_ID[clsId] ?: clsId.toString()
        else clsId.toString()

    private val HAZARD_LABELS = setOf(
        "person", "bicycle", "motorcycle", "car", "bus", "truck",
        "cat", "dog", "horse", "sheep", "cow",
        "traffic cone", "road barrier", "bollard", "pothole", "rock", "road_obstacle"
    )

    val REAL_HEIGHT_METERS: Map<String, Float> = mapOf(
        "person" to 1.65f,
        "bicycle" to 1.35f,
        "motorcycle" to 1.35f,
        "car" to 1.55f,
        "bus" to 3.00f,
        "truck" to 2.80f,
        "cat" to 0.35f,
        "dog" to 0.55f,
        "horse" to 1.55f,
        "sheep" to 0.85f,
        "cow" to 1.50f,
        "traffic light" to 0.80f,
        "stop sign" to 0.75f,
        "traffic sign" to 0.75f,
        "road sign" to 0.75f,
        "traffic cone" to 0.70f,
        "road barrier" to 1.00f,
        "bollard" to 0.90f,
        "pothole" to 0.50f,
        "rock" to 0.75f,
        "road_obstacle" to 1.00f
    )

    val REAL_WIDTH_METERS: Map<String, Float> = mapOf(
        "person" to 0.52f,
        "bicycle" to 0.65f,
        "motorcycle" to 0.78f,
        "car" to 1.78f,
        "bus" to 2.50f,
        "truck" to 2.35f,
        "cat" to 0.25f,
        "dog" to 0.32f,
        "horse" to 0.65f,
        "sheep" to 0.45f,
        "cow" to 0.75f,
        "traffic light" to 0.32f,
        "stop sign" to 0.75f,
        "traffic sign" to 0.75f,
        "road sign" to 0.75f,
        "traffic cone" to 0.36f,
        "road barrier" to 1.50f,
        "bollard" to 0.22f,
        "pothole" to 0.90f,
        "rock" to 0.85f,
        "road_obstacle" to 0.85f
    )

    fun estimateDistanceMeters(label: String, hRatio: Float, focalNorm: Float = 0.85f): Float {
        val realH = REAL_HEIGHT_METERS[label] ?: 1.50f
        val dist = (realH * focalNorm) / max(hRatio, 0.008f)
        return max(1.5f, min(130.0f, dist))
    }

    fun isHazardLabel(label: String): Boolean = label in HAZARD_LABELS

    /**
     * Normalized polygon vertices for 100m Deep-Horizon, Far-Watch (35-65m), Caution, and Danger corridors.
     */
    val HORIZON_100M_POLY = arrayOf(
        floatArrayOf(0.41f, 0.18f),
        floatArrayOf(0.59f, 0.18f),
        floatArrayOf(0.68f, 0.42f),
        floatArrayOf(0.32f, 0.42f)
    )

    val FAR_WATCH_POLY = arrayOf(
        floatArrayOf(0.37f, 0.24f),
        floatArrayOf(0.63f, 0.24f),
        floatArrayOf(0.76f, 0.56f),
        floatArrayOf(0.24f, 0.56f)
    )

    val CAUTION_POLY = arrayOf(
        floatArrayOf(0.34f, 0.36f),
        floatArrayOf(0.66f, 0.36f),
        floatArrayOf(0.92f, 0.96f),
        floatArrayOf(0.08f, 0.96f)
    )

    val DANGER_POLY = arrayOf(
        floatArrayOf(0.37f, 0.58f),
        floatArrayOf(0.63f, 0.58f),
        floatArrayOf(0.84f, 0.96f),
        floatArrayOf(0.16f, 0.96f)
    )

    fun pointInPolygon(poly: Array<FloatArray>, x: Float, y: Float): Boolean {
        var inside = false
        var j = poly.size - 1
        for (i in poly.indices) {
            val xi = poly[i][0]
            val yi = poly[i][1]
            val xj = poly[j][0]
            val yj = poly[j][1]
            val intersect = ((yi > y) != (yj > y)) &&
                (x < (xj - xi) * (y - yi) / ((yj - yi).takeIf { it != 0f } ?: 1e-6f) + xi)
            if (intersect) inside = !inside
            j = i
        }
        return inside
    }

    fun isEgoMountBox(label: String, normRect: RectF): Boolean =
        isEgoMountCoords(label, normRect.left, normRect.top, normRect.right, normRect.bottom)

    fun isEgoMountCoords(label: String, left: Float, top: Float, right: Float, bottom: Float): Boolean {
        val nw = right - left
        val ny1 = top
        val ny2 = bottom
        if (ny2 >= 0.95f && ny1 >= 0.38f && nw >= 0.72f) return true
        if ((label == "motorcycle" || label == "bicycle" || label == "train" || label == "person") &&
            ny2 >= 0.96f && ny1 >= 0.50f && nw >= 0.50f
        ) {
            return true
        }
        if (ny2 >= 0.94f && ny1 >= 0.48f && (left <= 0.04f || right >= 0.96f) && nw >= 0.24f) {
            return true
        }
        val cx = 0.5f * (left + right)
        if (ny2 >= 0.93f && ny1 >= 0.65f && nw >= 0.40f && cx in 0.25f..0.75f) {
            return true
        }
        return false
    }

    data class RiskOutcome(
        val risk: RiskLevel,
        val inCorridor: Boolean,
        val distanceMeters: Float,
        val isFar100m: Boolean
    )

    fun evaluateRisk(
        label: String,
        normRect: RectF,
        loomingRate: Float = 0f
    ): Pair<RiskLevel, Boolean> {
        val out = evaluateRiskDetailed(label, normRect, loomingRate)
        return out.risk to out.inCorridor
    }

    fun evaluateRiskDetailed(
        label: String,
        normRect: RectF,
        loomingRate: Float = 0f,
        overrideDistanceMeters: Float? = null
    ): RiskOutcome = evaluateRiskCoords(
        label = label,
        left = normRect.left,
        top = normRect.top,
        right = normRect.right,
        bottom = normRect.bottom,
        loomingRate = loomingRate,
        overrideDistanceMeters = overrideDistanceMeters
    )

    fun evaluateRiskCoords(
        label: String,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
        loomingRate: Float = 0f,
        overrideDistanceMeters: Float? = null
    ): RiskOutcome {
        val cx = (left + right) * 0.5f
        val by = bottom
        val hRatio = max(0f, bottom - top)
        val distM = overrideDistanceMeters?.coerceIn(1.5f, 130.0f)
            ?: estimateDistanceMeters(label, hRatio)

        val inDanger = pointInPolygon(DANGER_POLY, cx, by)
        val inCaution = pointInPolygon(CAUTION_POLY, cx, by)
        val inFar = pointInPolygon(FAR_WATCH_POLY, cx, by)
        val in100m = pointInPolygon(HORIZON_100M_POLY, cx, by)
        val inCorridor = inDanger || inCaution || inFar || in100m

        if (label !in HAZARD_LABELS) {
            return RiskOutcome(RiskLevel.SAFE, inCorridor, distM, false)
        }

        var isFar100m = false
        val risk = when {
            (inDanger && hRatio >= 0.12f) ||
                ((inDanger || inCaution) && hRatio >= 0.28f) ||
                ((inDanger || inCaution) && distM <= 10.0f) ||
                ((inDanger || inCaution) && hRatio >= 0.08f && loomingRate >= 0.16f) -> RiskLevel.DANGER
            inCaution && hRatio >= 0.042f -> RiskLevel.CAUTION
            hRatio >= 0.20f -> RiskLevel.CAUTION
            inFar && hRatio >= 0.022f -> RiskLevel.CAUTION
            in100m && hRatio >= 0.011f && distM <= 110.0f -> {
                isFar100m = true
                RiskLevel.CAUTION
            }
            else -> RiskLevel.SAFE
        }
        return RiskOutcome(risk, inCorridor, distM, isFar100m)
    }

    /**
     * Fast fog estimation from luminance contrast & brightness on a downsampled copy.
     */
    fun computeFogScore(bitmap: Bitmap): Float {
        val w = 64
        val h = 64
        val small = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(small)
        val pixels = IntArray(w * h)
        val lum = FloatArray(w * h)
        try {
            return computeFogScoreFast(bitmap, small, canvas, pixels, lum)
        } finally {
            small.recycle()
        }
    }

    private fun patchFogScore(lum: FloatArray, w: Int, rowStart: Int, rowEnd: Int): Float {
        if (rowEnd <= rowStart + 2 || w <= 2) return 0f
        var sum = 0.0
        var sumSq = 0.0
        val count = (rowEnd - rowStart) * w
        for (row in rowStart until rowEnd) {
            val rowOff = row * w
            for (col in 0 until w) {
                val y = lum[rowOff + col].toDouble()
                sum += y
                sumSq += y * y
            }
        }
        var edgeHits = 0
        for (row in (rowStart + 1) until (rowEnd - 1)) {
            val rowOff = row * w
            for (col in 1 until w - 1) {
                val idx = rowOff + col
                val gx = abs(lum[idx + 1] - lum[idx - 1])
                val gy = abs(lum[idx + w] - lum[idx - w])
                if (gx + gy > 30f) edgeHits++
            }
        }
        val mean = sum / count
        val std = sqrt(max(0.0, (sumSq / count) - (mean * mean)))
        val edgeDenom = max(1, (rowEnd - rowStart - 2) * (w - 2))
        val edgeDensity = edgeHits.toDouble() / edgeDenom

        val lowContrast = max(0f, min(1f, ((55.0 - std) / 35.0).toFloat()))
        val lowEdges = max(0f, min(1f, ((0.09 - edgeDensity) / 0.07).toFloat()))
        val brightHaze = max(0f, min(1f, ((mean - 110.0) / 90.0).toFloat()))
        return 0.50f * lowContrast + 0.35f * lowEdges + 0.15f * brightHaze
    }

    /**
     * Zero-allocation fog estimation reusing caller-owned 64x64 buffers (full frame + horizon band).
     */
    fun computeFogScoreFast(
        bitmap: Bitmap,
        smallBmp: Bitmap,
        smallCanvas: Canvas,
        pixels: IntArray,
        lum: FloatArray,
        srcRect: Rect = Rect(0, 0, bitmap.width, bitmap.height),
        dstRect: Rect = Rect(0, 0, smallBmp.width, smallBmp.height)
    ): Float {
        val w = smallBmp.width
        val h = smallBmp.height
        srcRect.set(0, 0, bitmap.width, bitmap.height)
        smallCanvas.drawBitmap(bitmap, srcRect, dstRect, null)
        smallBmp.getPixels(pixels, 0, w, 0, 0, w, h)

        for (i in pixels.indices) {
            val p = pixels[i]
            val r = (p shr 16) and 0xFF
            val g = (p shr 8) and 0xFF
            val b = p and 0xFF
            lum[i] = 0.299f * r + 0.587f * g + 0.114f * b
        }

        val fullScore = patchFogScore(lum, w, 0, h)
        val bandStart = (0.15f * h).toInt().coerceIn(0, h - 3)
        val bandEnd = (0.55f * h).toInt().coerceIn(bandStart + 3, h)
        val bandScore = patchFogScore(lum, w, bandStart, bandEnd)
        return max(fullScore, bandScore)
    }
}
