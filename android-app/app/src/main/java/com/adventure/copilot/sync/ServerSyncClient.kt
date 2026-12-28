package com.adventure.copilot.sync

import android.util.Base64
import com.adventure.copilot.memory.FieldTripEvent
import com.adventure.copilot.memory.MemoryEntry
import org.json.JSONObject
import java.io.BufferedReader
import java.io.File
import java.io.FileOutputStream
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

data class SyncUploadResult(
    val ok: Boolean,
    val serverId: Long = 0L,
    val message: String = ""
)

data class OtaModelInfo(
    val name: String,
    val sizeBytes: Long,
    val sha256: String,
    val updatedAt: String,
    val url: String
)

object ServerSyncClient {

    fun normalizeBaseUrl(raw: String): String {
        var trimmed = raw.trim().trimEnd('/')
        if (trimmed.isNotEmpty() && !trimmed.startsWith("http://") && !trimmed.startsWith("https://")) {
            trimmed = "http://$trimmed"
        }
        return trimmed
    }

    fun buildPayloadJson(
        entry: MemoryEntry,
        appVersion: String,
        imageBase64: String
    ): String {
        return JSONObject().apply {
            put("client_memory_id", entry.id)
            put("device_model", entry.deviceModel)
            put("app_version", appVersion)
            put("timestamp_ms", entry.timestampMs)
            put("source_label", entry.sourceLabel)
            put("event_type", entry.eventType)
            put("risk_level", entry.riskLevel)
            put("fog_score", entry.fogScore.toDouble())
            put("objects_csv", entry.objectsCsv)
            put("tags_csv", entry.tagsCsv)
            put("summary_vi", entry.summaryVi)
            put("gps_label", entry.gpsLabel)
            put("acceptance_status", entry.acceptanceStatus)
            put("detections_json", entry.detectionsJson)
            put("image_base64", imageBase64)
        }.toString()
    }

    fun checkHealth(rawBaseUrl: String): Pair<Boolean, String> {
        val baseUrl = normalizeBaseUrl(rawBaseUrl)
        if (baseUrl.isEmpty()) return false to "Chưa nhập địa chỉ Server"
        return try {
            val conn = (URL("$baseUrl/api/health").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 4000
                readTimeout = 4000
            }
            val code = conn.responseCode
            val body = BufferedReader(InputStreamReader(conn.inputStream)).use { it.readText() }
            conn.disconnect()
            if (code in 200..299) {
                val json = JSONObject(body)
                val total = json.optInt("total", 0)
                val accepted = json.optInt("accepted", 0)
                true to "Kết nối OK (Server đang có $total mục, $accepted đã duyệt)"
            } else {
                false to "Server trả về mã $code"
            }
        } catch (t: Throwable) {
            false to "Không nối được Server: ${t.message ?: t.javaClass.simpleName}"
        }
    }

    fun uploadMemory(rawBaseUrl: String, entry: MemoryEntry, appVersion: String): SyncUploadResult {
        val baseUrl = normalizeBaseUrl(rawBaseUrl)
        if (baseUrl.isEmpty()) return SyncUploadResult(false, message = "Thiếu URL Server")

        return try {
            val imgFile = File(entry.imagePath)
            val imageB64 = if (imgFile.exists() && imgFile.length() > 0L) {
                Base64.encodeToString(imgFile.readBytes(), Base64.NO_WRAP)
            } else {
                ""
            }
            val payload = buildPayloadJson(entry, appVersion, imageB64)

            val conn = (URL("$baseUrl/api/memories").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                connectTimeout = 7000
                readTimeout = 10000
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
            }
            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { writer ->
                writer.write(payload)
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.let { BufferedReader(InputStreamReader(it)).use { r -> r.readText() } } ?: ""
            conn.disconnect()

            if (code in 200..299) {
                val json = JSONObject(body)
                val sid = json.optLong("server_id", 0L)
                SyncUploadResult(true, serverId = sid, message = "Đã đồng bộ #$sid")
            } else {
                SyncUploadResult(false, message = "HTTP $code: $body")
            }
        } catch (t: Throwable) {
            SyncUploadResult(false, message = t.message ?: t.javaClass.simpleName)
        }
    }

    private fun escapeJson(raw: String): String {
        val sb = StringBuilder(raw.length + 8)
        for (ch in raw) {
            when (ch) {
                '\\' -> sb.append("\\\\")
                '"' -> sb.append("\\\"")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                else -> sb.append(ch)
            }
        }
        return sb.toString()
    }

    fun buildFieldEventsPayloadJson(
        events: List<FieldTripEvent>,
        deviceModel: String,
        appVersion: String
    ): String {
        val sb = StringBuilder(256 + events.size * 192)
        sb.append("{\"device_model\":\"").append(escapeJson(deviceModel))
            .append("\",\"app_version\":\"").append(escapeJson(appVersion))
            .append("\",\"events\":[")
        events.forEachIndexed { idx, ev ->
            if (idx > 0) sb.append(',')
            sb.append('{')
                .append("\"client_event_id\":").append(ev.id)
                .append(",\"session_id\":\"").append(escapeJson(ev.sessionId)).append('"')
                .append(",\"timestamp_ms\":").append(ev.timestampMs)
                .append(",\"latitude\":").append(ev.latitude)
                .append(",\"longitude\":").append(ev.longitude)
                .append(",\"speed_kmh\":").append(ev.speedKmh)
                .append(",\"risk_level\":\"").append(escapeJson(ev.riskLevel)).append('"')
                .append(",\"nearest_meters\":").append(ev.nearestMeters)
                .append(",\"ttc_seconds\":").append(ev.ttcSeconds)
                .append(",\"fog_score\":").append(ev.fogScore)
                .append(",\"inference_ms\":").append(ev.inferenceMs)
                .append(",\"objects_csv\":\"").append(escapeJson(ev.objectsCsv)).append('"')
                .append(",\"radar_source\":\"").append(escapeJson(ev.radarSource)).append('"')
                .append(",\"user_label\":\"").append(escapeJson(ev.userLabel)).append('"')
                .append('}')
        }
        sb.append("]}")
        return sb.toString()
    }

    fun uploadFieldEvents(
        rawBaseUrl: String,
        events: List<FieldTripEvent>,
        deviceModel: String,
        appVersion: String
    ): SyncUploadResult {
        val baseUrl = normalizeBaseUrl(rawBaseUrl)
        if (baseUrl.isEmpty()) return SyncUploadResult(false, message = "Thiếu URL Server")
        if (events.isEmpty()) return SyncUploadResult(true, message = "Không có log mới")

        return try {
            val payload = buildFieldEventsPayloadJson(events, deviceModel, appVersion)
            val conn = (URL("$baseUrl/api/field-trips/events").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                connectTimeout = 7000
                readTimeout = 10000
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
            }
            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { writer ->
                writer.write(payload)
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.let { BufferedReader(InputStreamReader(it)).use { r -> r.readText() } } ?: ""
            conn.disconnect()

            if (code in 200..299) {
                val json = JSONObject(body)
                val inserted = json.optInt("inserted", events.size)
                SyncUploadResult(true, serverId = inserted.toLong(), message = "Đã gửi $inserted log thực địa")
            } else {
                SyncUploadResult(false, message = "HTTP $code: $body")
            }
        } catch (t: Throwable) {
            SyncUploadResult(false, message = t.message ?: t.javaClass.simpleName)
        }
    }

    fun sha256Hex(file: File): String {
        if (!file.exists() || file.length() <= 0L) return ""
        val md = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(65536)
        file.inputStream().use { input ->
            while (true) {
                val n = input.read(buf)
                if (n <= 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    fun parseModelsManifestJson(body: String): List<OtaModelInfo> {
        val arrStart = body.indexOf("\"models\"")
        if (arrStart < 0) return emptyList()
        val bracketStart = body.indexOf('[', arrStart)
        if (bracketStart < 0) return emptyList()
        val bracketEnd = body.lastIndexOf(']')
        if (bracketEnd <= bracketStart) return emptyList()

        val list = mutableListOf<OtaModelInfo>()
        val objRegex = Regex("\\{([^{}]*)\\}")
        val strField = { block: String, key: String ->
            Regex("\"$key\"\\s*:\\s*\"((?:\\\\.|[^\"\\\\])*)\"").find(block)?.groupValues?.get(1)
                ?.replace("\\/", "/")
                ?.replace("\\\"", "\"")
                ?.trim()
                .orEmpty()
        }
        val longField = { block: String, key: String ->
            Regex("\"$key\"\\s*:\\s*(\\d+)").find(block)?.groupValues?.get(1)?.toLongOrNull() ?: 0L
        }

        val arraySlice = body.substring(bracketStart + 1, bracketEnd)
        for (match in objRegex.findAll(arraySlice)) {
            val block = match.groupValues[1]
            val name = strField(block, "name")
            if (name.isEmpty()) continue
            list.add(
                OtaModelInfo(
                    name = name,
                    sizeBytes = longField(block, "size_bytes"),
                    sha256 = strField(block, "sha256").lowercase(),
                    updatedAt = strField(block, "updated_at"),
                    url = strField(block, "url").ifEmpty { "/models/$name" }
                )
            )
        }
        return list
    }

    fun fetchModelsManifest(rawBaseUrl: String): Pair<Boolean, List<OtaModelInfo>> {
        val baseUrl = normalizeBaseUrl(rawBaseUrl)
        if (baseUrl.isEmpty()) return false to emptyList()
        return try {
            val conn = (URL("$baseUrl/api/models").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 4000
                readTimeout = 6000
            }
            val code = conn.responseCode
            val body = BufferedReader(InputStreamReader(conn.inputStream)).use { it.readText() }
            conn.disconnect()
            if (code in 200..299) {
                true to parseModelsManifestJson(body)
            } else {
                false to emptyList()
            }
        } catch (_: Throwable) {
            false to emptyList()
        }
    }

    fun downloadOtaModel(
        rawBaseUrl: String,
        model: OtaModelInfo,
        targetFile: File
    ): SyncUploadResult {
        val baseUrl = normalizeBaseUrl(rawBaseUrl)
        if (baseUrl.isEmpty()) return SyncUploadResult(false, message = "Thiếu URL Server")
        val endpoint = if (model.url.startsWith("http://") || model.url.startsWith("https://")) {
            model.url
        } else {
            val suffix = if (model.url.startsWith("/")) model.url else "/${model.url}"
            "$baseUrl$suffix"
        }

        targetFile.parentFile?.mkdirs()
        val tmpFile = File(targetFile.parentFile, "${targetFile.name}.tmp")
        return try {
            val conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 7000
                readTimeout = 30000
            }
            val code = conn.responseCode
            if (code !in 200..299) {
                conn.disconnect()
                return SyncUploadResult(false, message = "HTTP $code khi tải ${model.name}")
            }
            val buf = ByteArray(65536)
            conn.inputStream.use { input ->
                FileOutputStream(tmpFile).use { out ->
                    while (true) {
                        val n = input.read(buf)
                        if (n <= 0) break
                        out.write(buf, 0, n)
                    }
                    out.flush()
                }
            }
            conn.disconnect()

            if (model.sizeBytes > 0L && tmpFile.length() != model.sizeBytes) {
                tmpFile.delete()
                return SyncUploadResult(false, message = "Sai kích thước ${model.name}")
            }
            if (model.sha256.isNotEmpty()) {
                val actualHash = sha256Hex(tmpFile)
                if (!actualHash.equals(model.sha256, ignoreCase = true)) {
                    tmpFile.delete()
                    return SyncUploadResult(false, message = "Sai SHA-256 ${model.name}")
                }
            }
            if (targetFile.exists()) targetFile.delete()
            if (!tmpFile.renameTo(targetFile)) {
                tmpFile.copyTo(targetFile, overwrite = true)
                tmpFile.delete()
            }
            SyncUploadResult(true, message = "Đã cập nhật ${model.name}")
        } catch (t: Throwable) {
            tmpFile.delete()
            SyncUploadResult(false, message = t.message ?: t.javaClass.simpleName)
        }
    }
}
