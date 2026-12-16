package com.adventure.copilot.sensors

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import kotlin.math.abs

class MotionInattentionMonitor(context: Context) : SensorEventListener {

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val gyroSensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    val hasGyroscope: Boolean get() = gyroSensor != null

    private var sustainedTurnMs = 0L
    private var lastEventNs = 0L
    @Volatile var inattentionAlert: Boolean = false
        private set
    @Volatile var scenicPan: Boolean = false
        private set
    @Volatile var currentYawRate: Float = 0f
        private set

    fun start() {
        lastEventNs = 0L
        sustainedTurnMs = 0L
        gyroSensor?.let {
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_UI)
        }
    }

    fun stop() {
        sensorManager.unregisterListener(this)
        inattentionAlert = false
        scenicPan = false
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (event.sensor.type != Sensor.TYPE_GYROSCOPE) return
        val yawRate = event.values[1] // lateral rotation around vertical axis
        currentYawRate = yawRate

        if (lastEventNs == 0L) {
            lastEventNs = event.timestamp
            return
        }
        val dtMs = ((event.timestamp - lastEventNs) / 1_000_000L).coerceIn(0L, 200L)
        lastEventNs = event.timestamp

        val absRate = abs(yawRate)
        if (absRate >= 0.45f) {
            sustainedTurnMs += dtMs
        } else {
            sustainedTurnMs = (sustainedTurnMs - dtMs * 2).coerceAtLeast(0L)
        }

        inattentionAlert = sustainedTurnMs >= 1300L
        scenicPan = sustainedTurnMs in 500L..2200L && absRate in 0.25f..0.75f
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
}
