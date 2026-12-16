package com.adventure.copilot.sensor

import com.adventure.copilot.ai.AnalysisResult
import com.adventure.copilot.ai.RiskLevel
import com.adventure.copilot.ai.SafetyCorridorEvaluator
import kotlin.math.abs

data class RadarTarget(
    val id: Int,
    val distMeters: Float,
    val speedMps: Float,
    val angleDeg: Float,
    val label: String = "radar"
)

data class FusionState(
    val fusedRisk: RiskLevel,
    val targets: List<RadarTarget>,
    val nearestMeters: Float?,
    val usingHardwareSensor: Boolean,
    val far100mWarning: Boolean = false
)

object SensorFusionEngine {

    fun parseRadarPacket(packet: String): List<RadarTarget> {
        val trimmed = packet.trim()
        if (!trimmed.startsWith("RADAR:")) return emptyList()
        val body = trimmed.removePrefix("RADAR:")
        val list = mutableListOf<RadarTarget>()
        for (chunk in body.split(";")) {
            val parts = chunk.split(":")
            if (parts.size != 4) continue
            val id = parts[0].toIntOrNull() ?: continue
            val dist = parts[1].toFloatOrNull() ?: continue
            val speed = parts[2].toFloatOrNull() ?: continue
            val angle = parts[3].toFloatOrNull() ?: continue
            list.add(RadarTarget(id = id, distMeters = dist, speedMps = speed, angleDeg = angle))
        }
        return list
    }

    fun fuse(
        cameraResult: AnalysisResult,
        hwTargets: List<RadarTarget>,
        hwConnected: Boolean
    ): FusionState {
        val effectiveTargets = if (hwConnected && hwTargets.isNotEmpty()) {
            hwTargets.mapIndexed { idx, t ->
                val camLbl = cameraResult.detections.getOrNull(idx)?.label ?: "radar"
                t.copy(label = camLbl)
            }
        } else {
            cameraResult.detections.mapIndexed { idx, det ->
                val estDist = if (det.distanceMeters > 0f) {
                    det.distanceMeters
                } else {
                    SafetyCorridorEvaluator.estimateDistanceMeters(det.label, det.normRect.height())
                }
                val angle = (det.normRect.centerX() - 0.5f) * 65f
                RadarTarget(
                    id = idx + 1,
                    distMeters = estDist,
                    speedMps = 0f,
                    angleDeg = angle,
                    label = det.label
                )
            }
        }

        val nearest = effectiveTargets.minOfOrNull { it.distMeters }
        var fusedRisk = cameraResult.overallRisk
        var far100m = cameraResult.far100mWarning

        if (hwConnected) {
            var hasCloserCaution = false
            var hasFar100mCaution = false
            for (t in effectiveTargets) {
                val approaching = t.speedMps < -0.8f
                val ttc = if (approaching) t.distMeters / abs(t.speedMps) else 99f
                val inFrontCone = abs(t.angleDeg) <= 22f
                if (inFrontCone && (t.distMeters <= 8.0f || ttc <= 2.5f)) {
                    fusedRisk = RiskLevel.DANGER
                } else if (inFrontCone && t.distMeters <= 35.0f) {
                    hasCloserCaution = true
                    if (fusedRisk.priority < RiskLevel.CAUTION.priority) {
                        fusedRisk = RiskLevel.CAUTION
                    }
                } else if (inFrontCone && t.distMeters <= 105.0f) {
                    hasFar100mCaution = true
                    if (fusedRisk.priority < RiskLevel.CAUTION.priority) {
                        fusedRisk = RiskLevel.CAUTION
                    }
                }
            }
            far100m = (fusedRisk == RiskLevel.CAUTION) &&
                (hasFar100mCaution || cameraResult.far100mWarning) &&
                !hasCloserCaution &&
                (nearest == null || nearest >= 40f)
        }

        return FusionState(
            fusedRisk = fusedRisk,
            targets = effectiveTargets,
            nearestMeters = nearest,
            usingHardwareSensor = hwConnected,
            far100mWarning = far100m
        )
    }
}
