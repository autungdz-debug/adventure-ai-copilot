package com.adventure.copilot.ai

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class DistanceResult(
    val distanceM: Float,
    val rawPinholeM: Float,
    val geoDistanceM: Float,
    val neuralDistanceM: Float?,
    val groundDistanceM: Float?,
    val source: String
)

data class TrackedDistance(
    val smoothedDistM: Float,
    val relSpeedMps: Float,
    val source: String
)

data class TrackInput(
    val label: String,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val conf: Float,
    val distanceResult: DistanceResult
)

data class NmsBox(
    val clsId: Int,
    val label: String,
    val confidence: Float,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
)

object DistanceEstimator {

    private const val BASE_FOCAL_NORM = 0.85f
    private const val DEFAULT_CAMERA_HEIGHT_M = 1.25f
    private var depthScaleEma = 1.0f
    private var depthScaleInitialized = false

    fun resetDepthScale() {
        depthScaleEma = 1.0f
        depthScaleInitialized = false
    }

    fun currentDepthScale(): Float = depthScaleEma

    fun calibrateYoloDepthScale(
        samples: List<Pair<Float, Float>>
    ): Float {
        if (samples.isEmpty()) return depthScaleEma
        val ratios = FloatArray(samples.size)
        var count = 0
        for ((geoDist, rawDepth) in samples) {
            if (geoDist in 3.5f..22.0f && rawDepth in 1.2f..30.0f) {
                ratios[count++] = (geoDist / rawDepth).coerceIn(0.45f, 1.40f)
            }
        }
        if (count == 0) return depthScaleEma
        ratios.sort(0, count)
        val medianRatio = ratios[count / 2]
        depthScaleEma = if (!depthScaleInitialized) {
            depthScaleInitialized = true
            medianRatio
        } else {
            (0.72f * depthScaleEma + 0.28f * medianRatio).coerceIn(0.45f, 1.40f)
        }
        return depthScaleEma
    }

    val GROUND_CONTACT_LABELS: Set<String> = setOf(
        "person", "bicycle", "motorcycle", "car", "bus", "truck",
        "cat", "dog", "horse", "sheep", "cow",
        "traffic cone", "road barrier", "bollard", "pothole", "rock", "road_obstacle"
    )

    val SIDE_PROFILE_LABELS: Set<String> = setOf("bus", "truck", "car")
    val SIGN_SYNONYMS: Set<String> = setOf("traffic sign", "road sign", "stop sign")
    val HEAVY_VEHICLE_GROUP: Set<String> = setOf("car", "truck", "bus")
    val TWO_WHEELER_GROUP: Set<String> = setOf("motorcycle", "bicycle")

    fun estimateAspectFocalNorm(
        frameWidth: Int,
        frameHeight: Int,
        baseFocalNorm: Float = BASE_FOCAL_NORM
    ): Float {
        if (frameWidth <= 0 || frameHeight <= 0) return baseFocalNorm.coerceIn(0.50f, 1.35f)
        val aspect = (frameWidth.toFloat() / frameHeight.toFloat()).coerceIn(0.35f, 2.50f)
        return (baseFocalNorm * sqrt(aspect)).coerceIn(0.50f, 1.35f)
    }

    fun estimateBoxDistance(
        label: String,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
        frameWidth: Int,
        frameHeight: Int,
        conf: Float,
        neuralDepthM: Float? = null,
        horizonYNorm: Float = 0.36f,
        baseFocalNorm: Float = BASE_FOCAL_NORM
    ): DistanceResult {
        val x1 = left.coerceIn(0f, 1f)
        val y1 = top.coerceIn(0f, 1f)
        val x2 = right.coerceIn(x1, 1f)
        val y2 = bottom.coerceIn(y1, 1f)
        val wRatio = max(0f, x2 - x1)
        val hRatio = max(0f, y2 - y1)

        val realH = SafetyCorridorEvaluator.REAL_HEIGHT_METERS[label] ?: 1.50f
        val realW = SafetyCorridorEvaluator.REAL_WIDTH_METERS[label] ?: 0.85f
        val rawPinholeM = ((realH * baseFocalNorm) / max(hRatio, 0.008f)).coerceIn(1.5f, 130.0f)

        val aspect = if (frameWidth > 0 && frameHeight > 0) {
            frameWidth.toFloat() / frameHeight.toFloat()
        } else {
            16f / 9f
        }
        val fyNorm = estimateAspectFocalNorm(frameWidth, frameHeight, baseFocalNorm)
        val fxNorm = fyNorm / max(aspect, 0.25f)

        val dH = ((realH * fyNorm) / max(hRatio, 0.007f)).coerceIn(1.5f, 130.0f)
        val dW = ((realW * fxNorm) / max(wRatio, 0.006f)).coerceIn(1.5f, 130.0f)

        val expectedWh = realW / max(realH, 0.1f)
        val effW = if (frameWidth > 0) frameWidth.toFloat() else 1280f
        val effH = if (frameHeight > 0) frameHeight.toFloat() else 720f
        val obsWh = (wRatio * effW) / max(hRatio * effH, 1e-4f)
        val edgeClipped = (y1 <= 0.02f) || (y2 >= 0.96f)
        val isSideProfile = !edgeClipped && (label in SIDE_PROFILE_LABELS) && (obsWh > 2.2f * expectedWh)
        val occludedByAspect = obsWh > 1.45f * expectedWh

        val wWidth = when {
            isSideProfile -> 0f
            (edgeClipped || occludedByAspect) && wRatio >= 0.015f -> {
                if (occludedByAspect) {
                    val ratioExcess = ((obsWh / expectedWh) - 1.45f).coerceIn(0f, 1.0f)
                    0.65f + 0.25f * ratioExcess
                } else {
                    0.60f
                }
            }
            else -> 0f
        }
        val dPinhole = ((1f - wWidth) * dH + wWidth * dW).coerceIn(1.5f, 130.0f)

        val dy = y2 - horizonYNorm
        val dGround: Float? = if (label in GROUND_CONTACT_LABELS && dy > 0.015f && y2 < 0.96f) {
            ((DEFAULT_CAMERA_HEIGHT_M * fyNorm) / dy).coerceIn(1.5f, 130.0f)
        } else {
            null
        }

        val geoDistanceM = if (dGround != null) {
            val dyFactor = ((dy - 0.015f) / 0.030f).coerceIn(0f, 1f)
            val rangeFactor = if (dGround <= 40.0f) {
                1.0f
            } else {
                (1.0f - (dGround - 40.0f) / 50.0f).coerceIn(0.15f, 1.0f)
            }
            var wGround = 0.40f * dyFactor * rangeFactor
            val ratio = max(dGround / max(dPinhole, 0.5f), dPinhole / max(dGround, 0.5f))
            if (ratio > 2.8f) {
                wGround *= 0.45f
            }
            ((1f - wGround) * dPinhole + wGround * dGround).coerceIn(1.5f, 130.0f)
        } else {
            dPinhole
        }

        val validNeural = neuralDepthM?.takeIf { it.isFinite() && it in 1.0f..35.0f }
        if (validNeural != null) {
            var wNeural = when {
                validNeural <= 12.0f -> 0.55f
                validNeural >= 24.0f -> 0.0f
                else -> 0.55f * (24.0f - validNeural) / 12.0f
            }
            val vertOccluded = (edgeClipped || occludedByAspect) && !isSideProfile
            if ((vertOccluded || (validNeural < 0.70f * geoDistanceM && conf >= 0.35f)) && validNeural <= 16.0f) {
                wNeural = max(wNeural, 0.75f)
            }
            if (geoDistanceM >= 22.5f && validNeural >= 19.5f) {
                wNeural *= ((25.0f - geoDistanceM) / 3.5f).coerceIn(0f, 1f)
            }
            val mismatchRatio = max(
                geoDistanceM / max(validNeural, 0.5f),
                validNeural / max(geoDistanceM, 0.5f)
            )
            if (max(geoDistanceM, validNeural) > 18.0f && !vertOccluded && mismatchRatio > 2.5f && !(validNeural < 0.70f * geoDistanceM && validNeural <= 16.0f)) {
                wNeural = 0.0f
            }
            val fused = ((1f - wNeural) * geoDistanceM + wNeural * validNeural).coerceIn(1.5f, 130.0f)
            val source = when {
                wNeural > 0.05f -> "HYBRID_DEPTH"
                dGround != null -> "GEO_GROUND"
                else -> "GEO_CAL"
            }
            return DistanceResult(
                distanceM = fused,
                rawPinholeM = rawPinholeM,
                geoDistanceM = geoDistanceM,
                neuralDistanceM = validNeural,
                groundDistanceM = dGround,
                source = source
            )
        }

        val geoSource = if (dGround != null) "GEO_GROUND" else "GEO_CAL"
        return DistanceResult(
            distanceM = geoDistanceM,
            rawPinholeM = rawPinholeM,
            geoDistanceM = geoDistanceM,
            neuralDistanceM = null,
            groundDistanceM = dGround,
            source = geoSource
        )
    }

    /**
     * Sample central 60% of a detection bbox from a direct stretch-resized (scale_fill)
     * [depthH x depthW] metric depth map using the 35th percentile to resist background bleed-through.
     */
    fun sampleDirectDepthMap(
        depthMap: FloatArray,
        depthW: Int,
        depthH: Int,
        normLeft: Float,
        normTop: Float,
        normRight: Float,
        normBottom: Float
    ): Float? {
        if (depthW <= 0 || depthH <= 0 || depthMap.size < depthW * depthH) return null

        val px1 = normLeft.coerceIn(0f, 1f) * depthW
        val py1 = normTop.coerceIn(0f, 1f) * depthH
        val px2 = normRight.coerceIn(0f, 1f) * depthW
        val py2 = normBottom.coerceIn(0f, 1f) * depthH

        val bw = max(0f, px2 - px1)
        val bh = max(0f, py2 - py1)
        var ix1 = floor((px1 + 0.20f * bw).toDouble()).toInt().coerceIn(0, depthW - 1)
        var iy1 = floor((py1 + 0.20f * bh).toDouble()).toInt().coerceIn(0, depthH - 1)
        var ix2 = ceil((px2 - 0.20f * bw).toDouble()).toInt().coerceIn(0, depthW)
        var iy2 = ceil((py2 - 0.20f * bh).toDouble()).toInt().coerceIn(0, depthH)

        if (ix2 <= ix1 || iy2 <= iy1) {
            ix1 = floor(px1.toDouble()).toInt().coerceIn(0, depthW - 1)
            iy1 = floor(py1.toDouble()).toInt().coerceIn(0, depthH - 1)
            ix2 = ceil(px2.toDouble()).toInt().coerceIn(ix1 + 1, depthW)
            iy2 = ceil(py2.toDouble()).toInt().coerceIn(iy1 + 1, depthH)
        }

        val maxSamples = (ix2 - ix1) * (iy2 - iy1)
        if (maxSamples <= 0) return null

        val samples = FloatArray(maxSamples)
        var count = 0
        for (y in iy1 until iy2) {
            val rowOff = y * depthW
            for (x in ix1 until ix2) {
                val v = depthMap[rowOff + x]
                if (v.isFinite() && v > 0.2f && v < 180.0f) {
                    samples[count++] = v
                }
            }
        }
        if (count == 0) return null
        samples.sort(0, count)
        val p35Idx = ((count - 1) * 0.35f).toInt().coerceIn(0, count - 1)
        return samples[p35Idx]
    }

    fun iouCoords(
        leftA: Float,
        topA: Float,
        rightA: Float,
        bottomA: Float,
        leftB: Float,
        topB: Float,
        rightB: Float,
        bottomB: Float
    ): Float {
        val interL = max(leftA, leftB)
        val interT = max(topA, topB)
        val interR = min(rightA, rightB)
        val interB = min(bottomA, bottomB)
        val interArea = max(0f, interR - interL) * max(0f, interB - interT)
        if (interArea <= 0f) return 0f
        val areaA = max(0f, rightA - leftA) * max(0f, bottomA - topA)
        val areaB = max(0f, rightB - leftB) * max(0f, bottomB - topB)
        val union = areaA + areaB - interArea
        return if (union <= 0f) 0f else interArea / union
    }

    fun isSameOrSynonymGroup(labelA: String, labelB: String): Boolean {
        if (labelA == labelB) return true
        if (labelA in SIGN_SYNONYMS && labelB in SIGN_SYNONYMS) return true
        if (labelA in HEAVY_VEHICLE_GROUP && labelB in HEAVY_VEHICLE_GROUP) return true
        if (labelA in TWO_WHEELER_GROUP && labelB in TWO_WHEELER_GROUP) return true
        return false
    }

    fun shouldSuppressCrossClass(
        labelA: String,
        leftA: Float,
        topA: Float,
        rightA: Float,
        bottomA: Float,
        labelB: String,
        leftB: Float,
        topB: Float,
        rightB: Float,
        bottomB: Float,
        iouThreshold: Float = 0.45f
    ): Boolean {
        val iou = iouCoords(leftA, topA, rightA, bottomA, leftB, topB, rightB, bottomB)
        if (iou <= 0f) return false
        if (isSameOrSynonymGroup(labelA, labelB) && iou > iouThreshold) return true
        if ((labelA == "road_obstacle" || labelB == "road_obstacle") && iou > 0.38f) return true
        if (((labelA == "person" && labelB == "motorcycle") ||
                (labelA == "motorcycle" && labelB == "person")) && iou > 0.72f
        ) {
            return true
        }
        return false
    }

    fun applyCrossClassNms(
        candidates: List<NmsBox>,
        iouThreshold: Float = 0.45f
    ): List<NmsBox> {
        if (candidates.size <= 1) return candidates
        val sorted = candidates.sortedByDescending { it.confidence }
        val kept = ArrayList<NmsBox>(sorted.size)
        for (cand in sorted) {
            var suppressed = false
            for (k in kept) {
                if (shouldSuppressCrossClass(
                        k.label, k.left, k.top, k.right, k.bottom,
                        cand.label, cand.left, cand.top, cand.right, cand.bottom,
                        iouThreshold
                    )
                ) {
                    suppressed = true
                    break
                }
            }
            if (!suppressed) kept.add(cand)
        }
        return kept
    }
}

class DistanceKalmanTracker(
    private val maxMissed: Int = 4,
    private val iouMatchThresh: Float = 0.25f
) {
    private data class TrackState(
        val id: Int,
        var label: String,
        var left: Float,
        var top: Float,
        var right: Float,
        var bottom: Float,
        var cx: Float,
        var cy: Float,
        var distM: Float,
        var velMps: Float,
        var p00: Float,
        var p01: Float,
        var p10: Float,
        var p11: Float,
        var hits: Int,
        var missed: Int,
        var outlierStrikes: Int
    )

    private var nextId = 1
    private val tracks = mutableListOf<TrackState>()

    @Synchronized
    fun reset() {
        nextId = 1
        tracks.clear()
    }

    @Synchronized
    fun update(
        label: String,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
        conf: Float,
        distanceResult: DistanceResult,
        dtSec: Float
    ): TrackedDistance {
        return updateBatch(
            listOf(TrackInput(label, left, top, right, bottom, conf, distanceResult)),
            dtSec
        ).first()
    }

    @Synchronized
    fun updateBatch(inputs: List<TrackInput>, dtSec: Float): List<TrackedDistance> {
        val dt = dtSec.coerceIn(0.02f, 1.0f)
        for (t in tracks) {
            t.missed += 1
        }
        if (inputs.isEmpty()) {
            tracks.removeAll { it.missed > maxMissed }
            return emptyList()
        }

        val orderedIndices = inputs.indices.sortedByDescending { inputs[it].conf }
        val matchedTrackIds = HashSet<Int>(inputs.size)
        val out = arrayOfNulls<TrackedDistance>(inputs.size)

        for (idx in orderedIndices) {
            val item = inputs[idx]
            val cx = (item.left + item.right) * 0.5f
            val cy = (item.top + item.bottom) * 0.5f

            var bestTrack: TrackState? = null
            var bestScore = 0f

            for (t in tracks) {
                if (t.id in matchedTrackIds) continue
                if (!DistanceEstimator.isSameOrSynonymGroup(t.label, item.label)) continue

                val iou = DistanceEstimator.iouCoords(
                    t.left, t.top, t.right, t.bottom,
                    item.left, item.top, item.right, item.bottom
                )
                val centerDist = hypot((cx - t.cx).toDouble(), (cy - t.cy).toDouble()).toFloat()
                if (iou >= iouMatchThresh || centerDist <= 0.08f) {
                    val score = iou + max(0f, 0.12f - centerDist)
                    if (score > bestScore) {
                        bestScore = score
                        bestTrack = t
                    }
                }
            }

            val obsDist = item.distanceResult.distanceM.coerceIn(1.5f, 130.0f)
            val baseSource = item.distanceResult.source
            val hasNeural = item.distanceResult.neuralDistanceM != null && baseSource == "HYBRID_DEPTH"

            if (bestTrack == null) {
                val created = TrackState(
                    id = nextId++,
                    label = item.label,
                    left = item.left,
                    top = item.top,
                    right = item.right,
                    bottom = item.bottom,
                    cx = cx,
                    cy = cy,
                    distM = obsDist,
                    velMps = 0f,
                    p00 = 4.0f,
                    p01 = 0f,
                    p10 = 0f,
                    p11 = 64.0f,
                    hits = 1,
                    missed = 0,
                    outlierStrikes = 0
                )
                tracks.add(created)
                matchedTrackIds.add(created.id)
                out[idx] = TrackedDistance(obsDist, 0f, baseSource)
                continue
            }

            matchedTrackIds.add(bestTrack.id)
            bestTrack.label = item.label
            bestTrack.left = item.left
            bestTrack.top = item.top
            bestTrack.right = item.right
            bestTrack.bottom = item.bottom
            bestTrack.cx = cx
            bestTrack.cy = cy
            bestTrack.missed = 0
            bestTrack.hits += 1

            // 1D Constant-Velocity Kalman Predict
            val dt2 = dt * dt
            val dt3 = dt2 * dt
            val dt4 = dt2 * dt2
            val qAccelSq = 12.25f // (3.5 m/s^2)^2

            val dPred = (bestTrack.distM + bestTrack.velMps * dt).coerceIn(1.5f, 130.0f)
            val vPred = bestTrack.velMps.coerceIn(-45.0f, 45.0f)

            val fp00 = bestTrack.p00 + dt * bestTrack.p10
            val fp01 = bestTrack.p01 + dt * bestTrack.p11
            val fp10 = bestTrack.p10
            val fp11 = bestTrack.p11

            val pp00 = fp00 + fp01 * dt + 0.25f * dt4 * qAccelSq
            val pp01 = fp01 + 0.5f * dt3 * qAccelSq
            val pp10 = fp10 + fp11 * dt + 0.5f * dt3 * qAccelSq
            val pp11 = fp11 + dt2 * qAccelSq

            // Measurement noise + innovation gating
            var obsSigma = if (hasNeural && obsDist <= 18.0f) {
                max(0.6f, 0.06f * obsDist)
            } else {
                max(1.0f, 0.10f * obsDist)
            }
            val innov = obsDist - dPred
            val gate = max(12.0f, 0.45f * dPred)

            if (abs(innov) > gate) {
                bestTrack.outlierStrikes += 1
                if (bestTrack.outlierStrikes >= 2) {
                    // Persistent jump -> re-initialize filter state
                    bestTrack.distM = obsDist
                    bestTrack.velMps = 0f
                    bestTrack.p00 = 4.0f
                    bestTrack.p01 = 0f
                    bestTrack.p10 = 0f
                    bestTrack.p11 = 64.0f
                    bestTrack.outlierStrikes = 0
                    out[idx] = TrackedDistance(obsDist, 0f, baseSource)
                    continue
                }
                obsSigma *= 4.5f
            } else {
                bestTrack.outlierStrikes = 0
            }

            val rVar = obsSigma * obsSigma
            val s = max(1e-4f, pp00 + rVar)
            val k0 = pp00 / s
            val k1 = pp10 / s

            val dNew = (dPred + k0 * innov).coerceIn(1.5f, 130.0f)
            val vNew = (vPred + k1 * innov).coerceIn(-45.0f, 45.0f)

            bestTrack.distM = dNew
            bestTrack.velMps = vNew
            bestTrack.p00 = max(1e-3f, (1f - k0) * pp00)
            bestTrack.p01 = (1f - k0) * pp01
            bestTrack.p10 = pp10 - k1 * pp00
            bestTrack.p11 = max(1e-3f, pp11 - k1 * pp01)

            val outSource = if (hasNeural) "HYBRID_KALMAN" else "GEO_KALMAN"
            out[idx] = TrackedDistance(dNew, vNew, outSource)
        }

        tracks.removeAll { it.missed > maxMissed }
        return out.mapIndexed { idx, res ->
            res ?: TrackedDistance(inputs[idx].distanceResult.distanceM, 0f, inputs[idx].distanceResult.source)
        }
    }
}
