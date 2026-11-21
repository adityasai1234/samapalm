package org.samahealth.onboarding.recorder

import android.content.Context
import android.content.Intent
import android.util.Log
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors

/**
 * Starts and stops the recording Pi over the hotspot, so one button on the phone drives both devices
 * (the networked start/stop trigger). It does NOT align the clocks: fine alignment stays with the optical
 * LED/buzzer marker, reconciled after offload (CONTRACTS 3.4, D-036). This only removes the two-handed
 * start and tells the operator the Pi actually rolled.
 *
 * Talks to [palmppg.capture.trigger_server] over plain HTTP, guarded by a shared token. Every call runs on
 * a background thread and swallows its own errors into [status]; a missing or unreachable Pi never blocks
 * or crashes the phone recording. The feature is off (and [fromConfig] returns null) unless a base URL is set.
 *
 * Config, in order of precedence: intent extras [EXTRA_PI_URL]/[EXTRA_PI_TOKEN], then the
 * "sama_settings" SharedPreferences keys "pi_base_url"/"pi_token".
 */
class PiTrigger private constructor(private val baseUrl: String, private val token: String) {

    @Volatile var status: String = "Pi: idle"
        private set

    private val io = Executors.newSingleThreadExecutor { r -> Thread(r, "pi-trigger").apply { isDaemon = true } }

    /** Begin a Pi capture that brackets the phone clip; [videoSeconds] is the Pi's own auto-stop cap. */
    fun start(studyId: String, participantId: String, clipId: String, videoSeconds: Int) {
        val body = JSONObject()
            .put("study_id", studyId)
            .put("participant_id", participantId)
            .put("clip_id", clipId)
            // Pi auto-stops if the phone never sends /stop (lost link); the real stop comes from the button.
            .put("video_seconds", videoSeconds + AUTO_STOP_MARGIN_S)
        post("/start", body) { resp ->
            status = if (resp != null && resp.optBoolean("ok")) "Pi: REC" else "Pi: start failed"
        }
    }

    fun stop() {
        post("/stop", JSONObject()) { resp ->
            val frames = resp?.optJSONObject("result")?.optInt("n_frames_written", -1) ?: -1
            status = when {
                resp == null -> "Pi: stop failed"
                resp.optBoolean("ok") && frames >= 0 -> "Pi: done ($frames f)"
                else -> "Pi: stop err"
            }
        }
    }

    fun close() {
        io.shutdown()
    }

    private fun post(path: String, body: JSONObject, onResult: (JSONObject?) -> Unit) {
        io.execute {
            var conn: HttpURLConnection? = null
            try {
                conn = (URL(baseUrl + path).openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    connectTimeout = TIMEOUT_MS
                    readTimeout = TIMEOUT_MS
                    doOutput = true
                    setRequestProperty("Content-Type", "application/json")
                    setRequestProperty("X-Sama-Token", token)
                }
                conn.outputStream.use { it.write(body.toString().toByteArray()) }
                val code = conn.responseCode
                val text = (if (code in 200..299) conn.inputStream else conn.errorStream)
                    ?.bufferedReader()?.use { it.readText() } ?: ""
                val json = runCatching { JSONObject(text) }.getOrNull()
                Log.i(TAG, "$path -> $code $text")
                onResult(if (code in 200..299) json else null)
            } catch (e: Exception) {
                Log.w(TAG, "$path failed: ${e.message}")
                onResult(null)
            } finally {
                conn?.disconnect()
            }
        }
    }

    companion object {
        private const val TAG = "PiTrigger"
        private const val TIMEOUT_MS = 3000
        private const val AUTO_STOP_MARGIN_S = 30
        const val EXTRA_PI_URL = "pi_url"
        const val EXTRA_PI_TOKEN = "pi_token"

        /** Build from intent extras or "sama_settings" prefs; null (feature off) when no base URL is set. */
        fun fromConfig(context: Context, intent: Intent?): PiTrigger? {
            val prefs = context.getSharedPreferences("sama_settings", Context.MODE_PRIVATE)
            val url = (intent?.getStringExtra(EXTRA_PI_URL) ?: prefs.getString("pi_base_url", null))
                ?.trim()?.trimEnd('/')
            if (url.isNullOrEmpty()) return null
            val token = intent?.getStringExtra(EXTRA_PI_TOKEN) ?: prefs.getString("pi_token", "") ?: ""
            return PiTrigger(url, token)
        }
    }
}
