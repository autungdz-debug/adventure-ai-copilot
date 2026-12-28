package com.adventure.copilot.sensor

import com.adventure.copilot.ai.AnalysisResult
import com.adventure.copilot.ai.DetectionBox
import com.adventure.copilot.ai.RiskLevel
import com.adventure.copilot.ai.SafetyCorridorEvaluator
import com.adventure.copilot.sensors.SpeedDynamicsCalculator
import kotlin.math.abs
import kotlin.math.max

enum class RadarRangeMode(val labelVi: String) {
    AUTO("Tự động"),
    LD2450_SHORT("LD2450 (0.5-8m)"),
    SIM_77GHZ_LONG("77GHz/Mô phỏng (100m)")
}

data class RadarTarget(
    val id: Int,
    val distMeters: Float,
    val speedMps: Float,
    val angleDeg: Float,
    val label: String = "radar",
    val ttcSeconds: Float = 99.0f
)

data class FusionState(
    val fusedRisk: RiskLevel,
    val targets: List<RadarTarget>,
    val nearestMeters: Float?,
    val usingHardwareSensor: Boolean,
    val far100mWarning: Boolean = false,
    val minTtcSeconds: Float = 99.0f,
    val stationarySuppressed: Boolean = false
)

/**
 * Spatial/angular Radar-Camera fusion with 1D alpha-beta smoothing, dynamic TTC,
 * and stationary ego-speed clutter suppression.
 */
object SensorFusionEngine {

    private data class TrackState(
        var distM: Float,
        var speedMps: Float,
        var lastTimeMs: Long
    )

    private val trackHistory = mutableMapOf<Int, TrackState>()

    @Synchronized
    fun resetTracks() {
        trackHistory.clear()
    }

    /**
     * Parses both legacy `RADAR:<id>:<dist>:<speed>:<angle>;...`
     * and extended `RADAR_V2:<ts_ms>:<tof_min_m>:<crc8>|<id>:<dist>:<speed>:<angle>;...` packets.
     */
    fun parseRadarPacket(packet: String): List<RadarTarget> {
        val trimmed = packet.trim()
        var tofMinM: Float? = null
        val body = when {
            trimmed.startsWith("RADAR_V2:") -> {
                val content = trimmed.removePrefix("RADAR_V2:")
                val barIdx = content.indexOf('|')
                if (barIdx <= 0) return emptyList()
                val headerParts = content.substring(0, barIdx).split(":")
                val payload = content.substring(barIdx + 1)
                if (headerParts.size >= 2) {
                    val parsedTof = headerParts[1].toFloatOrNull()
                    if (parsedTof != null && parsedTof in 0.15f..3.99f) {
                        tofMinM = parsedTof
                    }
                }
                if (headerParts.size >= 3) {
                    val expectedCrc = headerParts[2].toIntOrNull(16) ?: return emptyList()
                    val actualCrc = computeXorChecksum(payload)
                    if (expectedCrc != actualCrc) return emptyList()
                }
                payload
            }
            trimmed.startsWith("RADAR:") -> trimmed.removePrefix("RADAR:")
            else -> return emptyList()
        }

        val list = mutableListOf<RadarTarget>()
        for (chunk in body.split(";")) {
            if (chunk.isBlank()) continue
            val parts = chunk.split(":")
            if (parts.size != 4) continue
            val id = parts[0].toIntOrNull() ?: continue
            val dist = parts[1].toFloatOrNull() ?: continue
            val speed = parts[2].toFloatOrNull() ?: continue
            val angle = parts[3].toFloatOrNull() ?: continue
            if (dist <= 0f || dist > 150f) continue
            list.add(RadarTarget(id = id, distMeters = dist, speedMps = speed, angleDeg = angle))
        }
        if (tofMinM != null) {
            val hasCenterClose = list.any { abs(it.angleDeg) <= 12f && abs(it.distMeters - tofMinM) <= 0.5f }
            if (!hasCenterClose) {
                list.add(RadarTarget(id = 99, distMeters = tofMinM, speedMps = 0f, angleDeg = 0f, label = "ToF_Obstacle"))
            }
        }
        return list
    }

    fun computeXorChecksum(data: String): Int {
        var xor = 0
        for (ch in data) {
            xor = (xor xor ch.code) and 0xFF
        }
        return xor
    }

    @Synchronized
    private fun smoothTarget(raw: RadarTarget, nowMs: Long): RadarTarget {
        val prev = trackHistory[raw.id]
        if (prev == null || (nowMs - prev.lastTimeMs) > 1200L || (nowMs - prev.lastTimeMs) < 15L || abs(raw.distMeters - prev.distM) > 12.0f) {
            trackHistory[raw.id] = TrackState(raw.distMeters, raw.speedMps, nowMs)
            return raw
        }
        val dtSec = ((nowMs - prev.lastTimeMs).coerceIn(20L, 1000L)) / 1000f
        val predictedDist = (prev.distM + prev.speedMps * dtSec).coerceIn(0.2f, 140f)
        val alpha = 0.58f
        val smoothedDist = alpha * raw.distMeters + (1f - alpha) * predictedDist
        val derivSpeed = (smoothedDist - prev.distM) / dtSec
        val smoothedSpeed = if (abs(raw.speedMps) > 0.05f) {
            0.70f * raw.speedMps + 0.30f * derivSpeed
        } else {
            0.50f * prev.speedMps + 0.50f * derivSpeed
        }
        prev.distM = smoothedDist
        prev.speedMps = smoothedSpeed
        prev.lastTimeMs = nowMs
        return raw.copy(distMeters = smoothedDist, speedMps = smoothedSpeed)
    }

    internal fun matchCandidateIndex(
        targetAngleDeg: Float,
        targetDistM: Float,
        camAnglesDeg: List<Float>,
        camDistsM: List<Float>,
        usedIndices: Set<Int>
    ): Int {
        var bestIdx = -1
        var bestCost = Float.MAX_VALUE
        for (i in camAnglesDeg.indices) {
            if (i in usedIndices) continue
            val angleDiff = abs(targetAngleDeg - camAnglesDeg[i])
            val distTol = max(6.0f, targetDistM * 0.45f)
            val distDiff = abs(targetDistM - camDistsM[i])
            if (angleDiff <= 18.0f && distDiff <= distTol) {
                val cost = (angleDiff / 15.0f) + (distDiff / distTol)
                if (cost < bestCost) {
                    bestCost = cost
                    bestIdx = i
                }
            }
        }
        return bestIdx
    }

    private fun matchCameraDetection(
        target: RadarTarget,
        detections: List<DetectionBox>,
        usedIndices: MutableSet<Int>
    ): DetectionBox? {
        if (detections.isEmpty()) return null
        val angles = detections.map { (it.normRect.centerX() - 0.5f) * 65f }
        val dists = detections.map {
            if (it.distanceMeters > 0f) it.distanceMeters
            else SafetyCorridorEvaluator.estimateDistanceMeters(it.label, it.normRect.height())
        }
        val bestIdx = matchCandidateIndex(target.angleDeg, target.distMeters, angles, dists, usedIndices)
        if (bestIdx >= 0) {
            usedIndices.add(bestIdx)
            return detections[bestIdx]
        }
        return null
    }

    fun propagateFusedDetections(
        detections: List<DetectionBox>,
        fusedTargets: List<RadarTarget>
    ): List<DetectionBox> {
        if (detections.isEmpty() || fusedTargets.isEmpty()) return detections
        val camAngles = detections.map { (it.normRect.centerX() - 0.5f) * 65f }
        val camDists = detections.map {
            if (it.distanceMeters > 0f) it.distanceMeters
            else SafetyCorridorEvaluator.estimateDistanceMeters(it.label, it.normRect.height())
        }
        val matches = matchTargetsToIndices(camAngles, camDists, fusedTargets)
        return detections.mapIndexed { idx, det ->
            val mt = matches[idx] ?: return@mapIndexed det
            val outcome = SafetyCorridorEvaluator.evaluateRiskDetailed(
                label = det.label,
                normRect = det.normRect,
                overrideDistanceMeters = mt.distMeters
            )
            val newRisk = if (outcome.risk.priority >= det.risk.priority) outcome.risk else det.risk
            det.copy(
                distanceMeters = mt.distMeters,
                relativeSpeedMps = if (mt.speedMps != 0f) mt.speedMps else det.relativeSpeedMps,
                distanceSource = "FUSION_${mt.label.uppercase()}",
                risk = newRisk
            )
        }
    }

    internal fun matchTargetsToIndices(
        camAngles: List<Float>,
        camDists: List<Float>,
        fusedTargets: List<RadarTarget>
    ): Array<RadarTarget?> {
        val used = mutableSetOf<Int>()
        val matched = arrayOfNulls<RadarTarget>(camAngles.size)
        for (t in fusedTargets) {
            if (t.id >= 100) continue
            val idx = matchCandidateIndex(t.angleDeg, t.distMeters, camAngles, camDists, used)
            if (idx >= 0) {
                used.add(idx)
                matched[idx] = t
            }
        }
        return matched
    }

    fun fuse(
        cameraResult: AnalysisResult,
        hwTargets: List<RadarTarget>,
        hwConnected: Boolean,
        egoSpeedMps: Float = 8.33f,
        hasGpsFix: Boolean = false,
        rangeMode: RadarRangeMode = RadarRangeMode.AUTO
    ): FusionState {
        val nowMs = System.currentTimeMillis()
        val thresholds = SpeedDynamicsCalculator.adaptiveThresholds(egoSpeedMps, hasGpsFix)
        val usedCamIndices = mutableSetOf<Int>()

        val effectiveTargets: List<RadarTarget> = if (hwConnected && hwTargets.isNotEmpty()) {
            val smoothed = hwTargets.map { t ->
                val st = smoothTarget(t, nowMs)
                val matchedCam = matchCameraDetection(st, cameraResult.detections, usedCamIndices)
                val closing = if (st.speedMps < -0.4f) abs(st.speedMps) else null
                val ttc = SpeedDynamicsCalculator.computeDynamicTtcSeconds(st.distMeters, egoSpeedMps, closing)
                st.copy(
                    label = matchedCam?.label ?: st.label,
                    ttcSeconds = ttc
                )
            }
            // Keep unmatched far camera detections (> 9m) when LD2450 short-range mode is active
            val extraCamTargets = if (rangeMode == RadarRangeMode.LD2450_SHORT) {
                cameraResult.detections.mapIndexedNotNull { idx, det ->
                    if (idx in usedCamIndices) return@mapIndexedNotNull null
                    val estDist = if (det.distanceMeters > 0f) det.distanceMeters else 0f
                    if (estDist <= 9.0f) return@mapIndexedNotNull null
                    val angle = (det.normRect.centerX() - 0.5f) * 65f
                    val ttc = SpeedDynamicsCalculator.computeDynamicTtcSeconds(estDist, egoSpeedMps)
                    RadarTarget(
                        id = 100 + idx,
                        distMeters = estDist,
                        speedMps = 0f,
                        angleDeg = angle,
                        label = det.label,
                        ttcSeconds = ttc
                    )
                }
            } else {
                emptyList()
            }
            smoothed + extraCamTargets
        } else {
            cameraResult.detections.mapIndexed { idx, det ->
                val estDist = if (det.distanceMeters > 0f) {
                    det.distanceMeters
                } else {
                    SafetyCorridorEvaluator.estimateDistanceMeters(det.label, det.normRect.height())
                }
                val angle = (det.normRect.centerX() - 0.5f) * 65f
                val ttc = SpeedDynamicsCalculator.computeDynamicTtcSeconds(estDist, egoSpeedMps)
                RadarTarget(
                    id = idx + 1,
                    distMeters = estDist,
                    speedMps = 0f,
                    angleDeg = angle,
                    label = det.label,
                    ttcSeconds = ttc
                )
            }
        }

        val nearest = effectiveTargets.minOfOrNull { it.distMeters }
        val minTtc = effectiveTargets
            .filter { abs(it.angleDeg) <= 22f }
            .minOfOrNull { it.ttcSeconds } ?: 99.0f

        var fusedRisk = cameraResult.overallRisk
        var far100m = cameraResult.far100mWarning
        var stationarySuppressed = false

        if (hwConnected) {
            var hasCloserCaution = false
            var hasFar100mCaution = false
            val maxHwEvalDist = if (rangeMode == RadarRangeMode.LD2450_SHORT) 8.5f else 105.0f

            for (t in effectiveTargets) {
                val isCamFar = t.id >= 100
                if (!isCamFar && t.distMeters > maxHwEvalDist) continue
                val ttc = t.ttcSeconds
                val inFrontCone = abs(t.angleDeg) <= 22f
                if (inFrontCone && (t.distMeters <= 8.0f || ttc <= 2.5f)) {
                    fusedRisk = RiskLevel.DANGER
                } else if (inFrontCone && t.distMeters <= thresholds.cautionDistM.coerceAtLeast(35.0f)) {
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

            if (fusedRisk == RiskLevel.CAUTION && hasFar100mCaution && !hasCloserCaution &&
                (nearest == null || nearest >= 40.0f)
            ) {
                far100m = true
            } else if (fusedRisk != RiskLevel.CAUTION || hasCloserCaution || (nearest != null && nearest < 40.0f)) {
                far100m = false
            }
        } else if (hasGpsFix && fusedRisk == RiskLevel.CAUTION && minTtc <= 2.5f && (nearest ?: 99f) <= thresholds.dangerDistM) {
            // Fast-moving motorcycle approaching an obstacle even before camera DANGER threshold
            fusedRisk = RiskLevel.DANGER
            far100m = false
        }

        // Ego-speed stationary clutter suppression (e.g. stopped at red light)
        if (thresholds.isStationary) {
            val anyImmediateThreat = effectiveTargets.any { t ->
                abs(t.angleDeg) <= 22f && (t.distMeters <= 2.5f || t.speedMps <= -2.0f)
            }
            if (!anyImmediateThreat && fusedRisk != RiskLevel.SAFE) {
                fusedRisk = RiskLevel.SAFE
                far100m = false
                stationarySuppressed = true
            }
        }

        return FusionState(
            fusedRisk = fusedRisk,
            targets = effectiveTargets,
            nearestMeters = nearest,
            usingHardwareSensor = hwConnected,
            far100mWarning = far100m,
            minTtcSeconds = minTtc,
            stationarySuppressed = stationarySuppressed
        )
    }
}
