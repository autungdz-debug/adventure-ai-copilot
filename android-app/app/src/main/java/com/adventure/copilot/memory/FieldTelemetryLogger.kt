package com.adventure.copilot.memory

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import com.adventure.copilot.ai.RiskLevel
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

data class FieldTripEvent(
    val id: Long,
    val sessionId: String,
    val timestampMs: Long,
    val latitude: Double,
    val longitude: Double,
    val speedKmh: Int,
    val riskLevel: String,
    val nearestMeters: Float,
    val ttcSeconds: Float,
    val fogScore: Float,
    val inferenceMs: Long,
    val objectsCsv: String,
    val radarSource: String,
    val userLabel: String, // AUTO, TP, FP, LATE
    val syncStatus: String
)

data class FieldStatsSummary(
    val sessionId: String,
    val totalEvents: Int,
    val tpCount: Int,
    val fpCount: Int,
    val lateCount: Int,
    val maxSpeedKmh: Int,
    val avgInferenceMs: Int,
    val unsyncedCount: Int
)

/**
 * Records GPS, speed, TTC, risk level, and rider field-test tags (TP / FP / LATE)
 * for scientific validation on real motorcycle routes.
 */
class FieldTelemetryLogger(context: Context) :
    SQLiteOpenHelper(context, "field_telemetry.db", null, 1) {

    @Volatile var currentSessionId: String = newSessionId()
        private set

    private var lastLogTimeMs: Long = 0L
    private var lastLoggedRisk: String = ""

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE field_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                timestamp_ms INTEGER NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                speed_kmh INTEGER NOT NULL,
                risk_level TEXT NOT NULL,
                nearest_meters REAL NOT NULL,
                ttc_seconds REAL NOT NULL,
                fog_score REAL NOT NULL,
                inference_ms INTEGER NOT NULL,
                objects_csv TEXT NOT NULL,
                radar_source TEXT NOT NULL,
                user_label TEXT NOT NULL DEFAULT 'AUTO',
                sync_status TEXT NOT NULL DEFAULT 'LOCAL_ONLY'
            )
            """.trimIndent()
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
    }

    fun startNewSession(): String {
        currentSessionId = newSessionId()
        return currentSessionId
    }

    @Synchronized
    fun logFrameThrottled(
        latitude: Double,
        longitude: Double,
        speedKmh: Int,
        riskLevel: RiskLevel,
        nearestMeters: Float?,
        ttcSeconds: Float,
        fogScore: Float,
        inferenceMs: Long,
        objectsCsv: String,
        radarSource: String
    ): Long {
        val now = System.currentTimeMillis()
        val riskEscalated = riskLevel.name != lastLoggedRisk && riskLevel != RiskLevel.SAFE
        if (!riskEscalated && (now - lastLogTimeMs) < 1200L) {
            return -1L
        }
        lastLogTimeMs = now
        lastLoggedRisk = riskLevel.name

        val values = ContentValues().apply {
            put("session_id", currentSessionId)
            put("timestamp_ms", now)
            put("latitude", latitude)
            put("longitude", longitude)
            put("speed_kmh", speedKmh)
            put("risk_level", riskLevel.name)
            put("nearest_meters", nearestMeters ?: -1f)
            put("ttc_seconds", ttcSeconds)
            put("fog_score", fogScore)
            put("inference_ms", inferenceMs)
            put("objects_csv", objectsCsv)
            put("radar_source", radarSource)
            put("user_label", "AUTO")
            put("sync_status", "LOCAL_ONLY")
        }
        return writableDatabase.insert("field_events", null, values)
    }

    /**
     * Quick-tags the latest CAUTION/DANGER alert (within 15s) as TP or FP,
     * or inserts a LATE marker when the rider spots a missed/late hazard via hardware volume keys.
     */
    @Synchronized
    fun tagFieldEvent(
        label: String,
        latitude: Double,
        longitude: Double,
        speedKmh: Int
    ): Boolean {
        val norm = label.uppercase(Locale.ROOT)
        if (norm !in setOf("TP", "FP", "LATE")) return false
        val now = System.currentTimeMillis()

        if (norm == "TP" || norm == "FP") {
            val cutoff = now - 15_000L
            readableDatabase.rawQuery(
                """
                SELECT id FROM field_events
                WHERE session_id = ? AND timestamp_ms >= ? AND risk_level IN ('CAUTION', 'DANGER')
                ORDER BY id DESC LIMIT 1
                """.trimIndent(),
                arrayOf(currentSessionId, cutoff.toString())
            ).use { c ->
                if (c.moveToFirst()) {
                    val targetId = c.getLong(0)
                    val cv = ContentValues().apply {
                        put("user_label", norm)
                        put("sync_status", "LOCAL_ONLY")
                    }
                    writableDatabase.update("field_events", cv, "id = ?", arrayOf(targetId.toString()))
                    return true
                }
            }
        }

        val values = ContentValues().apply {
            put("session_id", currentSessionId)
            put("timestamp_ms", now)
            put("latitude", latitude)
            put("longitude", longitude)
            put("speed_kmh", speedKmh)
            put("risk_level", if (norm == "LATE") "LATE_MANUAL" else "MANUAL_TAG")
            put("nearest_meters", -1f)
            put("ttc_seconds", 99.0f)
            put("fog_score", 0f)
            put("inference_ms", 0L)
            put("objects_csv", "manual_rider_tag")
            put("radar_source", "RiderKey")
            put("user_label", norm)
            put("sync_status", "LOCAL_ONLY")
        }
        writableDatabase.insert("field_events", null, values)
        return true
    }

    fun getUnsyncedEvents(limit: Int = 250): List<FieldTripEvent> {
        val out = mutableListOf<FieldTripEvent>()
        readableDatabase.rawQuery(
            """
            SELECT id, session_id, timestamp_ms, latitude, longitude, speed_kmh,
                   risk_level, nearest_meters, ttc_seconds, fog_score, inference_ms,
                   objects_csv, radar_source, user_label, sync_status
            FROM field_events
            WHERE sync_status != 'SYNCED'
            ORDER BY id ASC
            LIMIT ?
            """.trimIndent(),
            arrayOf(limit.toString())
        ).use { c ->
            while (c.moveToNext()) {
                out.add(
                    FieldTripEvent(
                        id = c.getLong(0),
                        sessionId = c.getString(1),
                        timestampMs = c.getLong(2),
                        latitude = c.getDouble(3),
                        longitude = c.getDouble(4),
                        speedKmh = c.getInt(5),
                        riskLevel = c.getString(6),
                        nearestMeters = c.getFloat(7),
                        ttcSeconds = c.getFloat(8),
                        fogScore = c.getFloat(9),
                        inferenceMs = c.getLong(10),
                        objectsCsv = c.getString(11),
                        radarSource = c.getString(12),
                        userLabel = c.getString(13),
                        syncStatus = c.getString(14)
                    )
                )
            }
        }
        return out
    }

    @Synchronized
    fun markEventsSynced(ids: List<Long>) {
        if (ids.isEmpty()) return
        val db = writableDatabase
        db.beginTransaction()
        try {
            val cv = ContentValues().apply { put("sync_status", "SYNCED") }
            for (id in ids) {
                db.update("field_events", cv, "id = ?", arrayOf(id.toString()))
            }
            db.setTransactionSuccessful()
        } finally {
            db.endTransaction()
        }
    }

    fun getCurrentSummary(): FieldStatsSummary {
        var total = 0
        var tp = 0
        var fp = 0
        var late = 0
        var maxSpd = 0
        var sumInf = 0L
        var infCnt = 0
        var unsynced = 0

        readableDatabase.rawQuery(
            """
            SELECT user_label, speed_kmh, inference_ms, sync_status
            FROM field_events
            WHERE session_id = ?
            """.trimIndent(),
            arrayOf(currentSessionId)
        ).use { c ->
            while (c.moveToNext()) {
                total++
                when (c.getString(0)) {
                    "TP" -> tp++
                    "FP" -> fp++
                    "LATE" -> late++
                }
                val spd = c.getInt(1)
                if (spd > maxSpd) maxSpd = spd
                val inf = c.getLong(2)
                if (inf > 0L) {
                    sumInf += inf
                    infCnt++
                }
                if (c.getString(3) != "SYNCED") unsynced++
            }
        }

        val allUnsynced = if (unsynced > 0) unsynced else countAllUnsynced()
        return FieldStatsSummary(
            sessionId = currentSessionId,
            totalEvents = total,
            tpCount = tp,
            fpCount = fp,
            lateCount = late,
            maxSpeedKmh = maxSpd,
            avgInferenceMs = if (infCnt > 0) (sumInf / infCnt).toInt() else 0,
            unsyncedCount = allUnsynced
        )
    }

    private fun countAllUnsynced(): Int {
        readableDatabase.rawQuery("SELECT COUNT(*) FROM field_events WHERE sync_status != 'SYNCED'", null).use { c ->
            return if (c.moveToFirst()) c.getInt(0) else 0
        }
    }

    companion object {
        private fun newSessionId(): String =
            "trip_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
    }
}
