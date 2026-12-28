package com.adventure.copilot.sensor

import kotlin.math.abs

enum class SimScenario(val labelVi: String) {
    OFF("Mô phỏng: TẮT"),
    CUT_IN_CROSS("Xe cắt ngang (6.5→2.5m)"),
    FOG_HIDDEN_CAR("Xuyên sương mù (7.5→4m)"),
    HIGHWAY_100M("Tầm xa 100m (96→14m)")
}

/**
 * Generates deterministic time-varying Radar target packets to demo & test
 * Sensor Fusion scenarios before ESP32 + HLK-LD2450 hardware is attached.
 */
class RadarScenarioSimulator {

    @Volatile var scenario: SimScenario = SimScenario.OFF
        private set

    private var startedAtMs: Long = 0L

    fun cycleScenario(nowMs: Long = System.currentTimeMillis()): SimScenario {
        val values = SimScenario.entries
        val next = values[(scenario.ordinal + 1) % values.size]
        setScenario(next, nowMs)
        return next
    }

    fun setScenario(next: SimScenario, nowMs: Long = System.currentTimeMillis()) {
        scenario = next
        startedAtMs = nowMs
    }

    fun isActive(): Boolean = scenario != SimScenario.OFF

    fun currentTargets(nowMs: Long = System.currentTimeMillis()): List<RadarTarget> {
        if (scenario == SimScenario.OFF) return emptyList()
        val elapsedSec = ((nowMs - startedAtMs).coerceAtLeast(0L) % 8000L) / 1000f
        val phase = (elapsedSec / 8.0f).coerceIn(0f, 1f)

        return when (scenario) {
            SimScenario.OFF -> emptyList()
            SimScenario.CUT_IN_CROSS -> {
                val dist = 6.8f - phase * 4.3f
                val angle = 18.0f - phase * 17.5f
                listOf(
                    RadarTarget(
                        id = 1,
                        distMeters = dist,
                        speedMps = -6.2f,
                        angleDeg = angle,
                        label = "motorcycle"
                    )
                )
            }
            SimScenario.FOG_HIDDEN_CAR -> {
                val dist = 7.6f - phase * 3.8f
                val angle = (1.5f - phase * 2.0f)
                listOf(
                    RadarTarget(
                        id = 1,
                        distMeters = dist,
                        speedMps = -4.5f,
                        angleDeg = angle,
                        label = "car"
                    ),
                    RadarTarget(
                        id = 2,
                        distMeters = 5.5f + abs(phase - 0.5f) * 2.0f,
                        speedMps = -1.2f,
                        angleDeg = -14.0f,
                        label = "radar"
                    )
                )
            }
            SimScenario.HIGHWAY_100M -> {
                val dist = 96.0f - phase * 82.0f
                listOf(
                    RadarTarget(
                        id = 1,
                        distMeters = dist,
                        speedMps = -12.5f,
                        angleDeg = 1.8f,
                        label = "truck"
                    )
                )
            }
        }
    }
}
