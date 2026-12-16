package com.adventure.copilot

import com.adventure.copilot.ai.AnalysisResult
import com.adventure.copilot.ai.RiskLevel
import com.adventure.copilot.ai.SafetyCorridorEvaluator
import com.adventure.copilot.sensor.RadarTarget
import com.adventure.copilot.sensor.SensorFusionEngine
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
}
