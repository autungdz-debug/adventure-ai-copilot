package com.adventure.copilot.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import com.adventure.copilot.ai.AnalysisResult
import com.adventure.copilot.ai.RiskLevel
import com.adventure.copilot.ai.SafetyCorridorEvaluator
import kotlin.math.max
import kotlin.math.min

class OverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private var latestResult: AnalysisResult? = null
    private var frameW = 1
    private var frameH = 1
    private var fitCenter = false
    private val displayRect = RectF()
    private val corridorPath = Path()

    private val horizon100mPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(135, 190, 120, 255)
        style = Paint.Style.STROKE
        strokeWidth = 2.5f
    }
    private val farWatchCorridorPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(140, 70, 200, 255)
        style = Paint.Style.STROKE
        strokeWidth = 3f
    }
    private val cautionCorridorPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(170, 255, 193, 7)
        style = Paint.Style.STROKE
        strokeWidth = 4f
    }
    private val dangerCorridorPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(200, 244, 67, 54)
        style = Paint.Style.STROKE
        strokeWidth = 5f
    }
    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 5f
    }
    private val textBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(180, 15, 17, 22)
        style = Paint.Style.FILL
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 32f
        isFakeBoldText = true
    }

    fun updateResult(result: AnalysisResult?, sourceWidth: Int, sourceHeight: Int, fitCenterMode: Boolean) {
        latestResult = result
        frameW = sourceWidth.coerceAtLeast(1)
        frameH = sourceHeight.coerceAtLeast(1)
        fitCenter = fitCenterMode
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val vw = width.toFloat()
        val vh = height.toFloat()
        if (vw <= 0f || vh <= 0f) return

        computeDisplayRect(vw, vh, displayRect)

        drawCorridor(canvas, displayRect, SafetyCorridorEvaluator.HORIZON_100M_POLY, horizon100mPaint)
        drawCorridor(canvas, displayRect, SafetyCorridorEvaluator.FAR_WATCH_POLY, farWatchCorridorPaint)
        drawCorridor(canvas, displayRect, SafetyCorridorEvaluator.CAUTION_POLY, cautionCorridorPaint)
        drawCorridor(canvas, displayRect, SafetyCorridorEvaluator.DANGER_POLY, dangerCorridorPaint)

        val result = latestResult ?: return
        for (det in result.detections) {
            val left = displayRect.left + det.normRect.left * displayRect.width()
            val top = displayRect.top + det.normRect.top * displayRect.height()
            val right = displayRect.left + det.normRect.right * displayRect.width()
            val bottom = displayRect.top + det.normRect.bottom * displayRect.height()

            val color = when (det.risk) {
                RiskLevel.DANGER -> Color.rgb(244, 67, 54)
                RiskLevel.CAUTION -> Color.rgb(255, 193, 7)
                RiskLevel.SAFE -> Color.rgb(76, 175, 80)
            }
            boxPaint.color = color
            canvas.drawRect(left, top, right, bottom, boxPaint)

            val distStr = if (det.distanceMeters > 0f) " ${det.distanceMeters.toInt()}m" else ""
            val label = "${det.label} ${(det.confidence * 100).toInt()}%$distStr"
            val tw = textPaint.measureText(label)
            val labelTop = (top - 40f).coerceAtLeast(displayRect.top)
            canvas.drawRect(left, labelTop, left + tw + 14f, labelTop + 38f, textBgPaint)
            textPaint.color = color
            canvas.drawText(label, left + 7f, labelTop + 28f, textPaint)
        }
    }

    private fun computeDisplayRect(vw: Float, vh: Float, outRect: RectF) {
        // Match PreviewView.ScaleType.FILL_CENTER when live camera (!fitCenter), or ImageView.fitCenter when playing video
        val scale = if (fitCenter) min(vw / frameW, vh / frameH) else max(vw / frameW, vh / frameH)
        val dw = frameW * scale
        val dh = frameH * scale
        val left = (vw - dw) * 0.5f
        val top = (vh - dh) * 0.5f
        outRect.set(left, top, left + dw, top + dh)
    }

    private fun drawCorridor(canvas: Canvas, rect: RectF, poly: Array<FloatArray>, paint: Paint) {
        corridorPath.reset()
        poly.forEachIndexed { idx, pt ->
            val x = rect.left + pt[0] * rect.width()
            val y = rect.top + pt[1] * rect.height()
            if (idx == 0) corridorPath.moveTo(x, y) else corridorPath.lineTo(x, y)
        }
        corridorPath.close()
        canvas.drawPath(corridorPath, paint)
    }
}
