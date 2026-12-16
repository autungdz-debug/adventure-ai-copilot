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
    val distanceMeters: Float = 0f
)

data class AnalysisResult(
    val overallRisk: RiskLevel,
    val fogScore: Float,
    val isFoggy: Boolean,
    val detections: List<DetectionBox>,
    val inferenceMs: Long,
    val nearestMeters: Float? = null,
    val far100mWarning: Boolean = false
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
        "cat", "dog", "horse", "sheep", "cow", "road_obstacle"
    )

    private val REAL_HEIGHT_METERS: Map<String, Float> = mapOf(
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
        "road_obstacle" to 1.00f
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
        if ((label == "motorcycle" || label == "bicycle") &&
            ny2 >= 0.96f && ny1 >= 0.50f && nw >= 0.55f
        ) {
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
        loomingRate: Float = 0f
    ): RiskOutcome = evaluateRiskCoords(
        label = label,
        left = normRect.left,
        top = normRect.top,
        right = normRect.right,
        bottom = normRect.bottom,
        loomingRate = loomingRate
    )

    fun evaluateRiskCoords(
        label: String,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
        loomingRate: Float = 0f
    ): RiskOutcome {
        val cx = (left + right) * 0.5f
        val by = bottom
        val hRatio = max(0f, bottom - top)
        val distM = estimateDistanceMeters(label, hRatio)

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

    /**
     * Zero-allocation fog estimation reusing caller-owned 64x64 buffers.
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

        var sum = 0.0
        var sumSq = 0.0
        var edgeHits = 0

        for (i in pixels.indices) {
            val p = pixels[i]
            val r = (p shr 16) and 0xFF
            val g = (p shr 8) and 0xFF
            val b = p and 0xFF
            val y = 0.299f * r + 0.587f * g + 0.114f * b
            lum[i] = y
            sum += y
            sumSq += y * y
        }

        for (row in 1 until h - 1) {
            val rowOff = row * w
            for (col in 1 until w - 1) {
                val idx = rowOff + col
                val gx = abs(lum[idx + 1] - lum[idx - 1])
                val gy = abs(lum[idx + w] - lum[idx - w])
                if (gx + gy > 30f) edgeHits++
            }
        }

        val n = pixels.size.toDouble()
        val mean = sum / n
        val std = sqrt(max(0.0, (sumSq / n) - (mean * mean)))
        val edgeDensity = edgeHits.toDouble() / ((w - 2) * (h - 2))

        val lowContrast = max(0f, min(1f, ((55.0 - std) / 35.0).toFloat()))
        val lowEdges = max(0f, min(1f, ((0.10 - edgeDensity) / 0.08).toFloat()))
        val brightHaze = max(0f, min(1f, ((mean - 115.0) / 85.0).toFloat()))
        return 0.50f * lowContrast + 0.35f * lowEdges + 0.15f * brightHaze
    }
}
