package com.adventure.copilot.ui

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Rect
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import com.adventure.copilot.ai.AnalysisResult
import com.adventure.copilot.ai.RiskLevel
import com.adventure.copilot.sensor.FusionState
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Renders a top-down Bird's-Eye-View Spectral Point Cloud (Pseudo-LiDAR + Radar targets)
 * with pre-allocated buffers to avoid per-frame GC churn on mobile devices.
 */
class SpectralFusionView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private val sw = 64
    private val sh = 48
    private val smallBitmap = Bitmap.createBitmap(sw, sh, Bitmap.Config.ARGB_8888)
    private val smallCanvas = Canvas(smallBitmap)
    private val pixels = IntArray(sw * sh)
    private val srcRect = Rect()
    private val dstRect = Rect(0, 0, sw, sh)

    private var pointCoords = FloatArray(sw * sh * 2)
    private var pointColors = IntArray(sw * sh)
    private var pointCount = 0

    @Volatile private var latestFusion: FusionState? = null
    @Volatile private var latestAnalysis: AnalysisResult? = null

    private val bgPaint = Paint().apply { color = Color.rgb(11, 13, 18) }
    private val gridPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(42, 50, 64)
        style = Paint.Style.STROKE
        strokeWidth = 2f
    }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(140, 160, 185)
        textSize = 26f
    }
    private val pointPaint = Paint().apply {
        style = Paint.Style.FILL
    }
    private val arrowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val targetPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 4f
    }
    private val targetFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val targetTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 28f
        isFakeBoldText = true
    }
    private val arrowPath = Path()
    private val arcRect = RectF()

    @Synchronized
    fun updateFrame(bitmap: Bitmap, analysis: AnalysisResult, fusion: FusionState) {
        latestAnalysis = analysis
        latestFusion = fusion

        srcRect.set(0, 0, bitmap.width, bitmap.height)
        smallCanvas.drawBitmap(bitmap, srcRect, dstRect, null)
        smallBitmap.getPixels(pixels, 0, sw, 0, 0, sw, sh)

        val depthArr = analysis.depthMap
        val dW = analysis.depthWidth
        val dH = analysis.depthHeight
        val hasRealDepth = depthArr != null && dW > 0 && dH > 0 && depthArr.size >= dW * dH

        var count = 0
        for (row in (sh / 6) until (sh - 2)) {
            val vNorm = row.toFloat() / sh
            val zNorm = (1f - vNorm).coerceIn(0.02f, 1f)
            val fallbackWorldZ = 1.5f + zNorm * 108.5f
            val rowOff = row * sw
            val dRow = if (hasRealDepth) ((vNorm * dH).toInt().coerceIn(0, dH - 1)) * dW else 0
            for (col in 0 until sw) {
                val p = pixels[rowOff + col]
                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF
                val luma = (0.299f * r + 0.587f * g + 0.114f * b) / 255f

                val worldZ = if (hasRealDepth) {
                    val dCol = ((col.toFloat() / sw) * dW).toInt().coerceIn(0, dW - 1)
                    val dVal = depthArr!![dRow + dCol]
                    if (dVal.isFinite() && dVal in 1.2f..32.0f) dVal else fallbackWorldZ
                } else {
                    fallbackWorldZ
                }
                val closeness = (1f - (worldZ / 110f)).coerceIn(0f, 1f)
                val xNorm = (col.toFloat() / sw) - 0.5f
                val worldX = xNorm * (worldZ * 0.90f)
                val specVal = (closeness * 0.78f + luma * 0.22f).coerceIn(0f, 1f)

                pointCoords[count * 2] = worldX
                pointCoords[count * 2 + 1] = worldZ
                pointColors[count] = spectrumColor(specVal)
                count++
            }
        }
        pointCount = count
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val vw = width.toFloat()
        val vh = height.toFloat()
        if (vw <= 0f || vh <= 0f) return

        canvas.drawRect(0f, 0f, vw, vh, bgPaint)

        val bevCx = vw * 0.5f
        val bevBottom = vh - 190f
        val usableH = max(200f, bevBottom - 220f)
        val pxPerMZ = usableH / 110f
        val pxPerMX = vw / 76f

        // 1. Distance rings (10m..100m)
        for (d in DISTANCE_RINGS) {
            val r = d * pxPerMZ
            arcRect.set(bevCx - r, bevBottom - r, bevCx + r, bevBottom + r)
            canvas.drawArc(arcRect, 215f, 110f, false, gridPaint)
            canvas.drawText("${d}m", bevCx + r * 0.52f, bevBottom - r * 0.82f, labelPaint)
        }

        // 2. Spectral point cloud dots
        val count = pointCount
        for (i in 0 until count) {
            val wx = pointCoords[i * 2]
            val wz = pointCoords[i * 2 + 1]
            val sx = bevCx + wx * pxPerMX
            val sy = bevBottom - wz * pxPerMZ
            if (sx in 10f..(vw - 10f) && sy in 160f..bevBottom) {
                pointPaint.color = pointColors[i]
                canvas.drawRect(sx - 3f, sy - 3f, sx + 3f, sy + 3f, pointPaint)
            }
        }

        // 3. Trajectory corridor arrows (1..5)
        val fusion = latestFusion
        val risk = fusion?.fusedRisk ?: RiskLevel.SAFE
        val baseArrowColor = colorForRisk(risk)
        for (idx in ARROW_DISTANCES.indices) {
            val distM = ARROW_DISTANCES[idx]
            val ay = bevBottom - distM * pxPerMZ
            arrowPath.reset()
            arrowPath.moveTo(bevCx, ay - 14f)
            arrowPath.lineTo(bevCx - 12f, ay + 10f)
            arrowPath.lineTo(bevCx + 12f, ay + 10f)
            arrowPath.close()

            arrowPaint.color = if (distM <= 6f && risk == RiskLevel.DANGER) {
                Color.rgb(244, 67, 54)
            } else {
                baseArrowColor
            }
            canvas.drawPath(arrowPath, arrowPaint)
            canvas.drawText("${idx + 1}", bevCx + 16f, ay + 8f, labelPaint)
        }

        // 4. Fused Radar / Depth targets
        val targets = fusion?.targets.orEmpty()
        for (t in targets) {
            val rad = Math.toRadians(t.angleDeg.toDouble())
            val sx = bevCx + (t.distMeters * sin(rad)).toFloat() * pxPerMX
            val sy = bevBottom - (t.distMeters * cos(rad)).toFloat() * pxPerMZ
            if (sx !in 20f..(vw - 20f) || sy !in 160f..bevBottom) continue

            val tColor = when {
                t.distMeters <= 10f -> Color.rgb(244, 67, 54)
                t.distMeters <= 40f -> Color.rgb(255, 193, 7)
                t.distMeters <= 105f -> Color.rgb(255, 152, 0)
                else -> Color.rgb(76, 175, 80)
            }
            targetPaint.color = tColor
            targetFillPaint.color = tColor
            targetTextPaint.color = tColor
            canvas.drawCircle(sx, sy, 16f, targetPaint)
            canvas.drawCircle(sx, sy, 6f, targetFillPaint)
            canvas.drawText("${t.label} ${"%.1f".format(t.distMeters)}m", sx + 20f, sy + 8f, targetTextPaint)
        }

        // 5. Ego vehicle marker
        targetFillPaint.color = Color.WHITE
        canvas.drawRect(bevCx - 16f, bevBottom - 16f, bevCx + 16f, bevBottom + 12f, targetFillPaint)
        canvas.drawText("XE CỦA BẠN", bevCx - 70f, bevBottom + 44f, labelPaint)
    }

    private fun colorForRisk(risk: RiskLevel): Int = when (risk) {
        RiskLevel.DANGER -> Color.rgb(244, 67, 54)
        RiskLevel.CAUTION -> Color.rgb(255, 193, 7)
        RiskLevel.SAFE -> Color.rgb(76, 175, 80)
    }

    private fun spectrumColor(v: Float): Int {
        val x = min(1f, max(0f, v))
        val r = ((x - 0.45f) * 3.2f).coerceIn(0f, 1f)
        val g = (1f - kotlin.math.abs(x - 0.52f) * 2.2f).coerceIn(0f, 1f)
        val b = ((0.55f - x) * 2.6f).coerceIn(0f, 1f)
        return Color.argb(215, (r * 255).toInt(), (g * 255).toInt(), (b * 255).toInt())
    }

    private companion object {
        val DISTANCE_RINGS = intArrayOf(10, 25, 50, 75, 100)
        val ARROW_DISTANCES = floatArrayOf(8f, 22f, 45f, 70f, 95f)
    }
}
