package com.adventure.copilot

import com.adventure.copilot.ai.AnalysisResult
import com.adventure.copilot.ai.DistanceEstimator
import com.adventure.copilot.ai.DistanceKalmanTracker
import com.adventure.copilot.ai.NmsBox
import com.adventure.copilot.ai.RiskLevel
import com.adventure.copilot.ai.SafetyCorridorEvaluator
import com.adventure.copilot.ai.TrackInput
import com.adventure.copilot.memory.FieldTripEvent
import com.adventure.copilot.sensor.RadarRangeMode
import com.adventure.copilot.sensor.RadarScenarioSimulator
import com.adventure.copilot.sensor.RadarTarget
import com.adventure.copilot.sensor.SensorFusionEngine
import com.adventure.copilot.sensor.SimScenario
import com.adventure.copilot.sensors.SpeedDynamicsCalculator
import com.adventure.copilot.sync.ServerSyncClient
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SafetyAndFusionTest {

    @Test
    fun testMetricDistanceUpTo100m() {
        val farCarDist = SafetyCorridorEvaluator.estimateDistanceMeters("car", 0.013f)
        assertTrue("Expected ~100m for distant car, got $farCarDist", farCarDist in 90f..115f)

        val nearCarDist = SafetyCorridorEvaluator.estimateDistanceMeters("car", 0.25f)
        assertTrue("Expected ~5.3m for near car, got $nearCarDist", nearCarDist in 4.5f..6.5f)
    }

    @Test
    fun test100mEarlyWarningTrigger() {
        // Distant car centered in 100m corridor (cx=0.50, bottom=0.28, h=0.014 -> ~94m)
        val out = SafetyCorridorEvaluator.evaluateRiskCoords(
            label = "car",
            left = 0.485f,
            top = 0.266f,
            right = 0.515f,
            bottom = 0.280f
        )
        assertEquals(RiskLevel.CAUTION, out.risk)
        assertTrue(out.inCorridor)
        assertTrue(out.isFar100m)
        assertTrue(out.distanceMeters >= 85f)
    }

    @Test
    fun testDangerAndLoomingTrigger() {
        // Close car in danger zone
        val close = SafetyCorridorEvaluator.evaluateRiskCoords(
            label = "car",
            left = 0.38f,
            top = 0.62f,
            right = 0.62f,
            bottom = 0.88f
        )
        assertEquals(RiskLevel.DANGER, close.risk)

        // Approaching rapidly (loomingRate >= 0.16)
        val looming = SafetyCorridorEvaluator.evaluateRiskCoords(
            label = "motorcycle",
            left = 0.45f,
            top = 0.52f,
            right = 0.55f,
            bottom = 0.61f,
            loomingRate = 0.22f
        )
        assertEquals(RiskLevel.DANGER, looming.risk)
    }

    @Test
    fun testEgoMountSuppression() {
        assertTrue(SafetyCorridorEvaluator.isEgoMountCoords("motorcycle", 0.10f, 0.55f, 0.90f, 0.98f))
        assertFalse(SafetyCorridorEvaluator.isEgoMountCoords("car", 0.42f, 0.40f, 0.58f, 0.62f))
    }

    @Test
    fun testRadarPacketAnd100mFusion() {
        val targets = SensorFusionEngine.parseRadarPacket("RADAR:1:92.5:-8.0:2.5;2:7.2:-4.0:-5.0")
        assertEquals(2, targets.size)
        assertEquals(92.5f, targets[0].distMeters, 0.01f)

        val safeCam = AnalysisResult(
            overallRisk = RiskLevel.SAFE,
            fogScore = 0.1f,
            isFoggy = false,
            detections = emptyList(),
            inferenceMs = 20L
        )

        // 95m target should raise 100m early warning
        val farFusion = SensorFusionEngine.fuse(
            cameraResult = safeCam,
            hwTargets = listOf(RadarTarget(1, 95.0f, -2.0f, 3.0f)),
            hwConnected = true
        )
        assertEquals(RiskLevel.CAUTION, farFusion.fusedRisk)
        assertTrue(farFusion.far100mWarning)

        // 7.5m approaching target should trigger DANGER
        val nearFusion = SensorFusionEngine.fuse(
            cameraResult = safeCam,
            hwTargets = listOf(RadarTarget(1, 7.5f, -4.5f, 1.0f)),
            hwConnected = true
        )
        assertEquals(RiskLevel.DANGER, nearFusion.fusedRisk)

        // Mixed targets (18m + 95m) should NOT suppress mid-range warning as 100m
        val mixedFusion = SensorFusionEngine.fuse(
            cameraResult = safeCam,
            hwTargets = listOf(
                RadarTarget(1, 18.0f, -1.0f, 1.0f),
                RadarTarget(2, 95.0f, -2.0f, 2.0f)
            ),
            hwConnected = true
        )
        assertEquals(RiskLevel.CAUTION, mixedFusion.fusedRisk)
        assertFalse(mixedFusion.far100mWarning)
    }

    @Test
    fun testNormalizeServerUrl() {
        assertEquals("http://192.168.1.50:8765", ServerSyncClient.normalizeBaseUrl("192.168.1.50:8765/"))
        assertEquals("https://api.example.com", ServerSyncClient.normalizeBaseUrl("https://api.example.com/"))
    }

    @Test
    fun testRadarV2ChecksumAndSpatialMatching() {
        val payload = "1:6.50:-4.20:12.0;2:18.00:-1.00:-15.0"
        val crc = SensorFusionEngine.computeXorChecksum(payload).toString(16).padStart(2, '0')
        val validPacket = "RADAR_V2:123456:2.40:$crc|$payload"
        val parsed = SensorFusionEngine.parseRadarPacket(validPacket)
        assertEquals(3, parsed.size)
        assertEquals(6.5f, parsed[0].distMeters, 0.01f)
        assertEquals("ToF_Obstacle", parsed[2].label)
        assertEquals(2.40f, parsed[2].distMeters, 0.01f)

        val corruptPacket = "RADAR_V2:123456:2.40:ff|$payload"
        assertTrue(SensorFusionEngine.parseRadarPacket(corruptPacket).isEmpty())

        // Spatial matching should pick index 1 (+13 deg, 6.8m), not index 0 (-18 deg, 15m)
        val matchedIdx = SensorFusionEngine.matchCandidateIndex(
            targetAngleDeg = 12.0f,
            targetDistM = 6.5f,
            camAnglesDeg = listOf(-18.0f, 13.0f),
            camDistsM = listOf(15.0f, 6.8f),
            usedIndices = emptySet()
        )
        assertEquals(1, matchedIdx)
    }

    @Test
    fun testDynamicTtcAndStationarySuppression() {
        val ttc = SpeedDynamicsCalculator.computeDynamicTtcSeconds(20f, 10f)
        assertEquals(2.0f, ttc, 0.05f)

        val safeCam = AnalysisResult(
            overallRisk = RiskLevel.CAUTION,
            fogScore = 0.1f,
            isFoggy = false,
            detections = emptyList(),
            inferenceMs = 20L,
            nearestMeters = 12f
        )
        // Stopped at red light (0.2 m/s, hasGpsFix=true) should suppress distant static CAUTION
        SensorFusionEngine.resetTracks()
        val stoppedFusion = SensorFusionEngine.fuse(
            cameraResult = safeCam,
            hwTargets = listOf(RadarTarget(1, 14.0f, 0.0f, 1.0f)),
            hwConnected = true,
            egoSpeedMps = 0.2f,
            hasGpsFix = true,
            rangeMode = RadarRangeMode.AUTO
        )
        assertEquals(RiskLevel.SAFE, stoppedFusion.fusedRisk)
        assertTrue(stoppedFusion.stationarySuppressed)
    }

    @Test
    fun testRadarSimulatorAndFieldPayload() {
        val sim = RadarScenarioSimulator()
        sim.setScenario(SimScenario.FOG_HIDDEN_CAR, nowMs = 1000L)
        assertTrue(sim.isActive())
        val targets = sim.currentTargets(nowMs = 3000L)
        assertEquals(2, targets.size)
        assertTrue(targets[0].distMeters in 3.5f..8.0f)

        val jsonStr = ServerSyncClient.buildFieldEventsPayloadJson(
            events = listOf(
                FieldTripEvent(
                    id = 1L,
                    sessionId = "trip_1",
                    timestampMs = 1700000000000L,
                    latitude = 21.45,
                    longitude = 105.64,
                    speedKmh = 42,
                    riskLevel = "CAUTION",
                    nearestMeters = 18.5f,
                    ttcSeconds = 2.1f,
                    fogScore = 0.35f,
                    inferenceMs = 38L,
                    objectsCsv = "car",
                    radarSource = "SIM_FOG",
                    userLabel = "TP",
                    syncStatus = "LOCAL_ONLY"
                )
            ),
            deviceModel = "Redmi Note 12 Pro",
            appVersion = "1.2.0"
        )
        assertTrue(jsonStr.contains("\"trip_1\""))
        assertTrue(jsonStr.contains("\"TP\""))
    }

    @Test
    fun testClassAndPriorsParityWithPython() {
        assertEquals(14, SafetyCorridorEvaluator.TARGET_CLASSES.size)
        assertEquals(21, SafetyCorridorEvaluator.REAL_HEIGHT_METERS.size)
        assertEquals(21, SafetyCorridorEvaluator.REAL_WIDTH_METERS.size)
        val expectedLabels = listOf(
            "person", "bicycle", "car", "motorcycle", "bus", "truck",
            "traffic light", "stop sign", "traffic sign", "road sign",
            "traffic cone", "road barrier", "bollard",
            "cat", "dog", "horse", "sheep", "cow",
            "pothole", "rock", "road_obstacle"
        )
        for (lbl in expectedLabels) {
            assertTrue("Missing REAL_HEIGHT_METERS for $lbl", SafetyCorridorEvaluator.REAL_HEIGHT_METERS.containsKey(lbl))
            assertTrue("Missing REAL_WIDTH_METERS for $lbl", SafetyCorridorEvaluator.REAL_WIDTH_METERS.containsKey(lbl))
        }
        assertTrue(SafetyCorridorEvaluator.TARGET_CLASSES.containsValue("road_obstacle"))
        assertEquals(0.75f, SafetyCorridorEvaluator.REAL_HEIGHT_METERS["traffic sign"] ?: 0f, 0.001f)
        assertEquals(0.70f, SafetyCorridorEvaluator.REAL_HEIGHT_METERS["traffic cone"] ?: 0f, 0.001f)
        assertEquals(0.50f, SafetyCorridorEvaluator.REAL_HEIGHT_METERS["pothole"] ?: 0f, 0.001f)
        assertTrue(SafetyCorridorEvaluator.isHazardLabel("pothole"))
        assertTrue(SafetyCorridorEvaluator.isHazardLabel("rock"))
        assertFalse(SafetyCorridorEvaluator.isHazardLabel("traffic sign"))
    }

    @Test
    fun testAspectFocalAndPortraitCalibration() {
        val landscapeFocal = DistanceEstimator.estimateAspectFocalNorm(1280, 720)
        val portraitFocal = DistanceEstimator.estimateAspectFocalNorm(720, 1280)
        assertEquals(0.85f * kotlin.math.sqrt(1280f / 720f), landscapeFocal, 0.005f)
        assertEquals(0.85f * kotlin.math.sqrt(720f / 1280f), portraitFocal, 0.005f)
        assertEquals(landscapeFocal * 720f, portraitFocal * 1280f, 1.0f)
        assertTrue("Expected portrait focal in 0.60..0.66, got $portraitFocal", portraitFocal in 0.60f..0.66f)

        // Same normalized height in portrait should yield a closer calibrated distance than raw 0.85 pinhole
        val res = DistanceEstimator.estimateBoxDistance(
            label = "car",
            left = 0.35f,
            top = 0.42f,
            right = 0.65f,
            bottom = 0.56f,
            frameWidth = 720,
            frameHeight = 1280,
            conf = 0.85f
        )
        assertTrue("Expected calibrated portrait distance < raw pinhole (${res.rawPinholeM})", res.distanceM < res.rawPinholeM)
        assertTrue("Expected ground distance cue for ground-contact car", res.groundDistanceM != null)
    }

    @Test
    fun testOcclusionWidthFallbackAndSideProfileGuard() {
        // Partially occluded car (bottom clipped by hood, wide relative to small visible height: obs_wh > 1.45 * expected_wh)
        val occluded = DistanceEstimator.estimateBoxDistance(
            label = "car",
            left = 0.35f,
            top = 0.88f,
            right = 0.65f,
            bottom = 0.99f,
            frameWidth = 1280,
            frameHeight = 720,
            conf = 0.82f
        )
        // Width 0.30 at 1280x720 -> d_w ≈ (1.78 * 0.478) / 0.30 ≈ 2.8m; raw pinhole from h=0.11 is ~12.0m
        assertTrue("Occlusion fallback should pull distance down toward width cue, got ${occluded.distanceM} vs raw ${occluded.rawPinholeM}", occluded.distanceM < occluded.rawPinholeM - 3.0f)

        // Broadside bus (obs_wh > 2.2 * expected_wh) must keep height pinhole rather than collapsing to width
        val sideBus = DistanceEstimator.estimateBoxDistance(
            label = "bus",
            left = 0.25f,
            top = 0.38f,
            right = 0.75f,
            bottom = 0.55f,
            frameWidth = 1280,
            frameHeight = 720,
            conf = 0.88f
        )
        assertTrue("Side-profile bus should remain near height-based estimate (~15m), got ${sideBus.distanceM}", sideBus.distanceM in 11.0f..18.5f)
    }

    @Test
    fun testGroundPlaneAndNeuralSaturationFusion() {
        // Ground-contact car vs elevated traffic light (no ground projection)
        val carGeo = DistanceEstimator.estimateBoxDistance(
            label = "car",
            left = 0.42f,
            top = 0.45f,
            right = 0.58f,
            bottom = 0.58f,
            frameWidth = 1280,
            frameHeight = 720,
            conf = 0.80f
        )
        assertTrue(carGeo.groundDistanceM != null)
        assertEquals("GEO_GROUND", carGeo.source)

        val signGeo = DistanceEstimator.estimateBoxDistance(
            label = "traffic light",
            left = 0.48f,
            top = 0.22f,
            right = 0.51f,
            bottom = 0.28f,
            frameWidth = 1280,
            frameHeight = 720,
            conf = 0.80f
        )
        assertEquals(null, signGeo.groundDistanceM)
        assertEquals("GEO_CAL", signGeo.source)

        // Near neural depth (5.0m) pulls estimate closer than geo (~7m)
        val nearNeural = DistanceEstimator.estimateBoxDistance(
            label = "car",
            left = 0.42f,
            top = 0.45f,
            right = 0.58f,
            bottom = 0.58f,
            frameWidth = 1280,
            frameHeight = 720,
            conf = 0.80f,
            neuralDepthM = 5.0f
        )
        assertEquals("HYBRID_DEPTH", nearNeural.source)
        assertTrue(nearNeural.distanceM < carGeo.geoDistanceM)

        // Saturated neural depth (>= 24m) carries zero weight
        val saturatedNeural = DistanceEstimator.estimateBoxDistance(
            label = "car",
            left = 0.42f,
            top = 0.45f,
            right = 0.58f,
            bottom = 0.58f,
            frameWidth = 1280,
            frameHeight = 720,
            conf = 0.80f,
            neuralDepthM = 28.0f
        )
        assertEquals(carGeo.geoDistanceM, saturatedNeural.distanceM, 0.01f)
        assertEquals("GEO_GROUND", saturatedNeural.source)
    }

    @Test
    fun testDirectScaleFillDepthSampling() {
        // Direct stretch-resize (scale_fill=True) maps normalized [0..1] directly onto [0..255].
        // Fill background with 35.0m, and place the object core at normalized x=[0.05..0.25], y=[0.40..0.65]
        // (pixels x=[12..64], y=[102..166]) with core 6.5m and outer rim 35.0m to verify central-60% 35th-percentile sampling.
        val depthMap = FloatArray(256 * 256) { 35.0f }
        // Core 60% of [0.05..0.25] x [0.40..0.65] -> x in [0.09..0.21] ([23..54]), y in [0.45..0.60] ([115..154])
        for (y in 115 until 154) {
            for (x in 23 until 54) {
                depthMap[y * 256 + x] = 6.5f
            }
        }
        val sampledLeftEdge = DistanceEstimator.sampleDirectDepthMap(
            depthMap = depthMap,
            depthW = 256,
            depthH = 256,
            normLeft = 0.05f,
            normTop = 0.40f,
            normRight = 0.25f,
            normBottom = 0.65f
        )
        assertTrue("Expected direct scale_fill depth ~6.5m, got $sampledLeftEdge", sampledLeftEdge != null && sampledLeftEdge in 6.0f..7.0f)

        // Also verify central detection with minor background bleed-through (25% pixels at 30m, 75% at 9.2m) picks 35th percentile = 9.2m
        val mixedMap = FloatArray(256 * 256) { 9.2f }
        for (y in 120 until 135) {
            for (x in 110 until 146) {
                mixedMap[y * 256 + x] = 30.0f
            }
        }
        val sampledCenter = DistanceEstimator.sampleDirectDepthMap(
            depthMap = mixedMap,
            depthW = 256,
            depthH = 256,
            normLeft = 0.40f,
            normTop = 0.40f,
            normRight = 0.60f,
            normBottom = 0.70f
        )
        assertTrue("Expected 35th percentile to reject background bleed-through (~9.2m), got $sampledCenter", sampledCenter != null && sampledCenter in 8.8f..9.6f)
    }

    @Test
    fun testKalmanTrackerSmoothingAndOverrideRisk() {
        val tracker = DistanceKalmanTracker()
        val rawDists = listOf(24.0f, 22.0f, 20.0f, 48.0f, 16.0f, 14.0f) // frame 3 has a 1-frame 48m outlier spike
        var lastTracked = tracker.update(
            label = "car",
            left = 0.44f,
            top = 0.48f,
            right = 0.56f,
            bottom = 0.60f,
            conf = 0.85f,
            distanceResult = com.adventure.copilot.ai.DistanceResult(
                distanceM = rawDists[0],
                rawPinholeM = rawDists[0],
                geoDistanceM = rawDists[0],
                neuralDistanceM = null,
                groundDistanceM = rawDists[0],
                source = "GEO_GROUND"
            ),
            dtSec = 0.1f
        )

        for (i in 1 until rawDists.size) {
            val d = rawDists[i]
            val syntheticRes = com.adventure.copilot.ai.DistanceResult(
                distanceM = d,
                rawPinholeM = d,
                geoDistanceM = d,
                neuralDistanceM = if (d <= 22f) d else null,
                groundDistanceM = d,
                source = if (d <= 22f) "HYBRID_DEPTH" else "GEO_GROUND"
            )
            lastTracked = tracker.updateBatch(
                listOf(
                    TrackInput(
                        label = "car",
                        left = 0.44f,
                        top = 0.48f,
                        right = 0.56f,
                        bottom = 0.60f,
                        conf = 0.85f,
                        distanceResult = syntheticRes
                    )
                ),
                dtSec = 0.1f
            ).first()
            if (i == 3) {
                // Single-frame 48m spike must be gated and remain near ~18-21m
                assertTrue("Spike should be gated, got ${lastTracked.smoothedDistM}", lastTracked.smoothedDistM < 25.0f)
            }
        }
        assertTrue("Approaching target should produce negative relative velocity, got ${lastTracked.relSpeedMps}", lastTracked.relSpeedMps < -3.0f)
        assertEquals("HYBRID_KALMAN", lastTracked.source)

        // Verify overrideDistanceMeters elevates risk tier when calibrated distance <= 10m in CAUTION corridor
        val baseOut = SafetyCorridorEvaluator.evaluateRiskCoords(
            label = "car",
            left = 0.46f,
            top = 0.46f,
            right = 0.54f,
            bottom = 0.54f
        )
        assertEquals(RiskLevel.CAUTION, baseOut.risk)

        val overrideOut = SafetyCorridorEvaluator.evaluateRiskCoords(
            label = "car",
            left = 0.46f,
            top = 0.46f,
            right = 0.54f,
            bottom = 0.54f,
            overrideDistanceMeters = 8.5f
        )
        assertEquals(RiskLevel.DANGER, overrideOut.risk)
        assertEquals(8.5f, overrideOut.distanceMeters, 0.01f)
    }

    @Test
    fun testCrossClassAndSynonymNms() {
        val candidates = listOf(
            NmsBox(2, "car", 0.88f, 0.40f, 0.45f, 0.60f, 0.65f),
            NmsBox(7, "truck", 0.62f, 0.41f, 0.45f, 0.61f, 0.66f), // duplicate heavy vehicle
            NmsBox(11, "stop sign", 0.79f, 0.75f, 0.25f, 0.83f, 0.35f),
            NmsBox(81, "traffic sign", 0.55f, 0.755f, 0.255f, 0.825f, 0.345f), // duplicate sign synonym
            NmsBox(0, "person", 0.81f, 0.12f, 0.50f, 0.19f, 0.72f) // distinct pedestrian
        )
        val kept = DistanceEstimator.applyCrossClassNms(candidates, iouThreshold = 0.45f)
        assertEquals(3, kept.size)
        assertEquals(listOf("car", "person", "stop sign"), kept.map { it.label })
    }

    @Test
    fun testRadarV2TofPropagationEgoCornerAndDepthScale() {
        // 1. RADAR_V2 ToF injection (both with LD2450 target and ToF-only empty payload)
        val payload = "1:7.00:-2.00:18.0"
        val crc = SensorFusionEngine.computeXorChecksum(payload).toString(16).padStart(2, '0')
        val parsed = SensorFusionEngine.parseRadarPacket("RADAR_V2:1000:1.75:$crc|$payload")
        assertEquals(2, parsed.size)
        assertTrue(parsed.any { it.label == "ToF_Obstacle" && kotlin.math.abs(it.distMeters - 1.75f) < 0.05f })

        val tofOnly = SensorFusionEngine.parseRadarPacket("RADAR_V2:1000:1.35:00|")
        assertEquals(1, tofOnly.size)
        assertEquals("ToF_Obstacle", tofOnly[0].label)
        assertEquals(1.35f, tofOnly[0].distMeters, 0.01f)

        // 2. Match & propagate fused radar distance back to risk tier (pure JVM without android.graphics.RectF stub)
        val matches = SensorFusionEngine.matchTargetsToIndices(
            camAngles = listOf(0.0f),
            camDists = listOf(10.5f),
            fusedTargets = listOf(RadarTarget(id = 1, distMeters = 7.2f, speedMps = -3.5f, angleDeg = 0f, label = "car"))
        )
        val matchedTarget = matches[0]
        assertTrue(matchedTarget != null)
        val updatedOutcome = SafetyCorridorEvaluator.evaluateRiskCoords(
            label = "car",
            left = 0.42f,
            top = 0.48f,
            right = 0.58f,
            bottom = 0.65f,
            overrideDistanceMeters = matchedTarget!!.distMeters
        )
        assertEquals(7.2f, updatedOutcome.distanceMeters, 0.05f)
        assertEquals(RiskLevel.DANGER, updatedOutcome.risk)

        // 3. Ego-mount bottom-corner & bottom-center helmet suppression
        assertTrue(SafetyCorridorEvaluator.isEgoMountCoords("car", 0.0f, 0.52f, 0.60f, 0.99f))
        assertTrue(SafetyCorridorEvaluator.isEgoMountCoords("person", 0.34f, 0.83f, 0.79f, 0.98f))

        // 4. Online depth scale EMA calibration
        DistanceEstimator.resetDepthScale()
        val scale = DistanceEstimator.calibrateYoloDepthScale(listOf(8.0f to 13.0f, 10.0f to 16.0f))
        assertTrue("Expected depth scale < 0.75, got $scale", scale < 0.75f)
        DistanceEstimator.resetDepthScale()
    }

    @Test
    fun testOtaModelManifestParsingSha256AndStorageResolution() {
        val manifestJson = """
            {
              "ok": true,
              "models": [
                {
                  "name": "yolov8n.onnx",
                  "size_bytes": 123456,
                  "sha256": "ABCDEF0123456789",
                  "updated_at": "2026-12-28 08:45:00",
                  "url": "/models/yolov8n.onnx"
                }
              ]
            }
        """.trimIndent()
        val parsed = ServerSyncClient.parseModelsManifestJson(manifestJson)
        assertEquals(1, parsed.size)
        assertEquals("yolov8n.onnx", parsed[0].name)
        assertEquals(123456L, parsed[0].sizeBytes)
        assertEquals("abcdef0123456789", parsed[0].sha256)

        val tmpDir = java.nio.file.Files.createTempDirectory("ota_test").toFile()
        try {
            assertEquals(null, com.adventure.copilot.ai.YoloOnnxDetector.resolveOtaModelFile(tmpDir, "yolov8n.onnx"))
            val otaDir = com.adventure.copilot.ai.YoloOnnxDetector.otaModelsDir(tmpDir)
            otaDir.mkdirs()
            val fakeOnnx = java.io.File(otaDir, "yolov8n.onnx")
            fakeOnnx.writeBytes("test-onnx-bytes".toByteArray())
            val resolved = com.adventure.copilot.ai.YoloOnnxDetector.resolveOtaModelFile(tmpDir, "yolov8n.onnx")
            assertEquals(fakeOnnx.absolutePath, resolved?.absolutePath)
            assertEquals(
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                run {
                    val abc = java.io.File(otaDir, "abc.bin")
                    abc.writeBytes("abc".toByteArray())
                    ServerSyncClient.sha256Hex(abc)
                }
            )
            val removed = com.adventure.copilot.ai.YoloOnnxDetector.clearOtaModels(tmpDir)
            assertEquals(2, removed)
            assertEquals(null, com.adventure.copilot.ai.YoloOnnxDetector.resolveOtaModelFile(tmpDir, "yolov8n.onnx"))
        } finally {
            tmpDir.deleteRecursively()
        }
    }
}
