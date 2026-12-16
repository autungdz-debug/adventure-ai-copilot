package com.adventure.copilot.memory

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import android.graphics.Bitmap
import android.os.Build
import android.os.Environment
import com.adventure.copilot.ai.AnalysisResult
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

data class MemoryEntry(
    val id: Long,
    val timestampMs: Long,
    val sourceLabel: String,
    val eventType: String,
    val riskLevel: String,
    val fogScore: Float,
    val objectsCsv: String,
    val tagsCsv: String,
    val summaryVi: String,
    val imagePath: String,
    val gpsLabel: String,
    val acceptanceStatus: String = "PENDING",
    val syncStatus: String = "LOCAL_ONLY",
    val deviceModel: String = Build.MODEL ?: "Android",
    val serverId: Long = 0L,
    val detectionsJson: String = "[]"
)

class MemoryDbHelper(private val context: Context) :
    SQLiteOpenHelper(context, "adventure_memories.db", null, 2) {

    private val lastCaptureByType = mutableMapOf<String, Long>()

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_ms INTEGER NOT NULL,
                source_label TEXT NOT NULL,
                event_type TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                fog_score REAL NOT NULL,
                objects_csv TEXT NOT NULL,
                tags_csv TEXT NOT NULL,
                summary_vi TEXT NOT NULL,
                image_path TEXT NOT NULL,
                gps_label TEXT NOT NULL,
                acceptance_status TEXT NOT NULL DEFAULT 'PENDING',
                sync_status TEXT NOT NULL DEFAULT 'LOCAL_ONLY',
                device_model TEXT NOT NULL DEFAULT 'Android',
                server_id INTEGER NOT NULL DEFAULT 0,
                detections_json TEXT NOT NULL DEFAULT '[]'
            )
            """.trimIndent()
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        if (oldVersion < 2) {
            db.execSQL("ALTER TABLE memories ADD COLUMN acceptance_status TEXT NOT NULL DEFAULT 'PENDING'")
            db.execSQL("ALTER TABLE memories ADD COLUMN sync_status TEXT NOT NULL DEFAULT 'LOCAL_ONLY'")
            db.execSQL("ALTER TABLE memories ADD COLUMN device_model TEXT NOT NULL DEFAULT 'Android'")
            db.execSQL("ALTER TABLE memories ADD COLUMN server_id INTEGER NOT NULL DEFAULT 0")
            db.execSQL("ALTER TABLE memories ADD COLUMN detections_json TEXT NOT NULL DEFAULT '[]'")
        }
    }

    private fun canCapture(eventType: String, cooldownMs: Long): Boolean {
        val now = System.currentTimeMillis()
        val prev = lastCaptureByType[eventType]
        if (prev == null || (now - prev) >= cooldownMs) {
            lastCaptureByType[eventType] = now
            return true
        }
        return false
    }

    @Synchronized
    fun evaluateAndSave(
        bitmap: Bitmap,
        sourceLabel: String,
        result: AnalysisResult,
        inattention: Boolean,
        scenicPan: Boolean,
        gpsProvider: () -> String,
        forceManual: Boolean = false
    ): MemoryEntry? {
        if (bitmap.isRecycled) return null
        val labels = result.detections.map { it.label }.distinct().sorted()
        val objectsCsv = if (labels.isEmpty()) "none" else labels.joinToString(", ")

        var eventType: String? = null
        var summaryVi = ""
        val tags = mutableListOf<String>()

        val distNote = result.nearestMeters?.let { " [${it.toInt()}m]" } ?: ""
        when {
            forceManual -> {
                eventType = "manual_capture"
                tags.addAll(listOf("thủ công", "khoảnh khắc", *labels.toTypedArray()))
                summaryVi = "Lưu thủ công$distNote ($objectsCsv)"
            }
            result.overallRisk.name == "DANGER" && canCapture("blackbox_incident", 3000L) -> {
                eventType = "blackbox_incident"
                tags.addAll(listOf("nguy hiểm", "hộp đen", "va chạm", *labels.toTypedArray()))
                summaryVi = "Hộp đen: Nguy hiểm cự ly gần$distNote ($objectsCsv)"
            }
            inattention && canCapture("inattention_alert", 4000L) -> {
                eventType = "inattention_alert"
                tags.addAll(listOf("mất tập trung", "quay đầu", "đèo dốc"))
                summaryVi = "Cảnh báo quay đầu / mất tập trung khi lái xe"
            }
            result.isFoggy && ("person" in labels || "car" in labels) && canCapture("fog_hazard", 4000L) -> {
                eventType = "fog_hazard"
                tags.addAll(listOf("sương mù", "tầm nhìn thấp", *labels.toTypedArray()))
                summaryVi = "Sương mù dày (${"%.2f".format(result.fogScore)}) có $objectsCsv$distNote"
            }
            scenicPan && result.overallRisk.name == "SAFE" && canCapture("scenic_moment", 5000L) -> {
                eventType = "scenic_moment"
                tags.addAll(listOf("phong cảnh", "ngắm cảnh", "auto-vlog"))
                summaryVi = "Khoảnh khắc quay ngắm phong cảnh"
            }
            ("stop sign" in labels || "traffic light" in labels) && canCapture("traffic_landmark", 5000L) -> {
                eventType = "traffic_landmark"
                tags.addAll(listOf("biển báo", "giao lộ", *labels.toTypedArray()))
                summaryVi = "Điểm mốc giao thông ($objectsCsv)"
            }
            result.overallRisk.name == "CAUTION" && canCapture("caution_traffic", 5000L) -> {
                eventType = "caution_traffic"
                tags.addAll(listOf("chú ý", "giao thông", *labels.toTypedArray()))
                if (result.far100mWarning) {
                    tags.add("tầm xa 100m")
                    summaryVi = "Cảnh báo sớm 100m$distNote ($objectsCsv)"
                } else {
                    summaryVi = "Chú ý vật cản phía trước$distNote ($objectsCsv)"
                }
            }
        }

        if (eventType == null) return null
        if (result.isFoggy && "sương mù" !in tags) tags.add("sương mù")

        val gpsLabel = gpsProvider()

        val baseDir = context.getExternalFilesDir(Environment.DIRECTORY_PICTURES) ?: context.filesDir
        val capDir = File(baseDir, "captures").apply { mkdirs() }
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(Date())
        val file = File(capDir, "${eventType}_$stamp.jpg")

        FileOutputStream(file).use { out ->
            bitmap.compress(Bitmap.CompressFormat.JPEG, 86, out)
        }

        val now = System.currentTimeMillis()
        val tagsCsv = tags.distinct().joinToString(", ")
        val acceptanceStatus = if (forceManual) "ACCEPTED" else "PENDING"
        val deviceModel = Build.MODEL ?: "Android"
        val detArr = JSONArray()
        for (d in result.detections) {
            detArr.put(
                JSONObject().apply {
                    put("label", d.label)
                    put("conf", d.confidence.toDouble())
                    put("risk", d.risk.name)
                    put("dist_m", d.distanceMeters.toDouble())
                    put("x1", d.normRect.left.toDouble())
                    put("y1", d.normRect.top.toDouble())
                    put("x2", d.normRect.right.toDouble())
                    put("y2", d.normRect.bottom.toDouble())
                }
            )
        }
        val detectionsJson = detArr.toString()

        val values = ContentValues().apply {
            put("timestamp_ms", now)
            put("source_label", sourceLabel)
            put("event_type", eventType)
            put("risk_level", result.overallRisk.name)
            put("fog_score", result.fogScore)
            put("objects_csv", objectsCsv)
            put("tags_csv", tagsCsv)
            put("summary_vi", summaryVi)
            put("image_path", file.absolutePath)
            put("gps_label", gpsLabel)
            put("acceptance_status", acceptanceStatus)
            put("sync_status", "LOCAL_ONLY")
            put("device_model", deviceModel)
            put("server_id", 0L)
            put("detections_json", detectionsJson)
        }
        val rowId = writableDatabase.insert("memories", null, values)

        return MemoryEntry(
            id = rowId,
            timestampMs = now,
            sourceLabel = sourceLabel,
            eventType = eventType,
            riskLevel = result.overallRisk.name,
            fogScore = result.fogScore,
            objectsCsv = objectsCsv,
            tagsCsv = tagsCsv,
            summaryVi = summaryVi,
            imagePath = file.absolutePath,
            gpsLabel = gpsLabel,
            acceptanceStatus = acceptanceStatus,
            syncStatus = "LOCAL_ONLY",
            deviceModel = deviceModel,
            serverId = 0L,
            detectionsJson = detectionsJson
        )
    }

    fun searchMemories(query: String): List<MemoryEntry> {
        val terms = query.trim().lowercase(Locale.ROOT).split(" ").filter { it.isNotBlank() }
        val list = mutableListOf<MemoryEntry>()
        readableDatabase.rawQuery(
            """
            SELECT id, timestamp_ms, source_label, event_type, risk_level,
                   fog_score, objects_csv, tags_csv, summary_vi, image_path, gps_label,
                   acceptance_status, sync_status, device_model, server_id, detections_json
            FROM memories
            ORDER BY id DESC
            """.trimIndent(),
            null
        ).use { c ->
            while (c.moveToNext()) {
                val entry = MemoryEntry(
                    id = c.getLong(0),
                    timestampMs = c.getLong(1),
                    sourceLabel = c.getString(2),
                    eventType = c.getString(3),
                    riskLevel = c.getString(4),
                    fogScore = c.getFloat(5),
                    objectsCsv = c.getString(6),
                    tagsCsv = c.getString(7),
                    summaryVi = c.getString(8),
                    imagePath = c.getString(9),
                    gpsLabel = c.getString(10),
                    acceptanceStatus = c.getString(11),
                    syncStatus = c.getString(12),
                    deviceModel = c.getString(13),
                    serverId = c.getLong(14),
                    detectionsJson = c.getString(15)
                )
                if (terms.isEmpty()) {
                    list.add(entry)
                } else {
                    val haystack = "${entry.eventType} ${entry.riskLevel} ${entry.objectsCsv} ${entry.tagsCsv} ${entry.summaryVi} ${entry.sourceLabel} ${entry.acceptanceStatus} ${entry.syncStatus}".lowercase(Locale.ROOT)
                    if (terms.all { it in haystack }) {
                        list.add(entry)
                    }
                }
            }
        }
        return list
    }

    fun updateAcceptanceStatus(id: Long, acceptanceStatus: String) {
        val values = ContentValues().apply {
            put("acceptance_status", acceptanceStatus)
            put("sync_status", "LOCAL_ONLY")
        }
        writableDatabase.update("memories", values, "id = ?", arrayOf(id.toString()))
    }

    fun markSynced(id: Long, serverId: Long) {
        val values = ContentValues().apply {
            put("sync_status", "SYNCED")
            put("server_id", serverId)
        }
        writableDatabase.update("memories", values, "id = ?", arrayOf(id.toString()))
    }

    fun markSyncFailed(id: Long) {
        val values = ContentValues().apply {
            put("sync_status", "FAILED")
        }
        writableDatabase.update("memories", values, "id = ?", arrayOf(id.toString()))
    }

    fun getAcceptedUnsyncedMemories(): List<MemoryEntry> {
        val list = mutableListOf<MemoryEntry>()
        readableDatabase.rawQuery(
            """
            SELECT id, timestamp_ms, source_label, event_type, risk_level,
                   fog_score, objects_csv, tags_csv, summary_vi, image_path, gps_label,
                   acceptance_status, sync_status, device_model, server_id, detections_json
            FROM memories
            WHERE acceptance_status IN ('ACCEPTED', 'REJECTED') AND sync_status != 'SYNCED'
            ORDER BY id ASC
            """.trimIndent(),
            null
        ).use { c ->
            while (c.moveToNext()) {
                list.add(
                    MemoryEntry(
                        id = c.getLong(0),
                        timestampMs = c.getLong(1),
                        sourceLabel = c.getString(2),
                        eventType = c.getString(3),
                        riskLevel = c.getString(4),
                        fogScore = c.getFloat(5),
                        objectsCsv = c.getString(6),
                        tagsCsv = c.getString(7),
                        summaryVi = c.getString(8),
                        imagePath = c.getString(9),
                        gpsLabel = c.getString(10),
                        acceptanceStatus = c.getString(11),
                        syncStatus = c.getString(12),
                        deviceModel = c.getString(13),
                        serverId = c.getLong(14),
                        detectionsJson = c.getString(15)
                    )
                )
            }
        }
        return list
    }

    fun countAll(): Int {
        readableDatabase.rawQuery("SELECT COUNT(*) FROM memories", null).use { c ->
            return if (c.moveToFirst()) c.getInt(0) else 0
        }
    }

    fun countReadyToSync(): Int {
        readableDatabase.rawQuery(
            "SELECT COUNT(*) FROM memories WHERE acceptance_status IN ('ACCEPTED', 'REJECTED') AND sync_status != 'SYNCED'",
            null
        ).use { c ->
            return if (c.moveToFirst()) c.getInt(0) else 0
        }
    }
}
