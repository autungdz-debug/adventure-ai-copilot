package com.adventure.copilot.audio

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Handler
import android.os.Looper
import android.speech.tts.TextToSpeech
import java.util.Locale

class VoiceAlertManager(context: Context) : TextToSpeech.OnInitListener {

    private var tts: TextToSpeech? = TextToSpeech(context.applicationContext, this)
    private var ttsReady = false
    private val toneGen = try {
        ToneGenerator(AudioManager.STREAM_MUSIC, 90)
    } catch (_: Throwable) {
        null
    }
    private val mainHandler = Handler(Looper.getMainLooper())
    private val lastAlertMs = mutableMapOf<String, Long>()
    @Volatile var enabled: Boolean = true

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            tts?.setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANCE_NAVIGATION_GUIDANCE)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            val res = tts?.setLanguage(Locale("vi", "VN"))
            if (res == TextToSpeech.LANG_MISSING_DATA || res == TextToSpeech.LANG_NOT_SUPPORTED) {
                tts?.language = Locale.US
            }
            tts?.setSpeechRate(1.1f)
            ttsReady = true
        }
    }

    fun triggerDangerBeep() {
        if (!enabled) return
        val now = System.currentTimeMillis()
        val prev = lastAlertMs["danger_beep"] ?: 0L
        if (now - prev < 1400L) return
        lastAlertMs["danger_beep"] = now

        toneGen?.startTone(ToneGenerator.TONE_PROP_BEEP2, 160)
        mainHandler.postDelayed({
            if (enabled) {
                toneGen?.startTone(ToneGenerator.TONE_PROP_BEEP2, 160)
            }
        }, 210L)
    }

    fun speakWarning(key: String, message: String, cooldownMs: Long = 5000L) {
        if (!enabled || !ttsReady) return
        val now = System.currentTimeMillis()
        val prev = lastAlertMs[key] ?: 0L
        if (now - prev < cooldownMs) return
        lastAlertMs[key] = now
        tts?.speak(message, TextToSpeech.QUEUE_FLUSH, null, key)
    }

    fun release() {
        mainHandler.removeCallbacksAndMessages(null)
        tts?.stop()
        tts?.shutdown()
        tts = null
        toneGen?.release()
    }
}
