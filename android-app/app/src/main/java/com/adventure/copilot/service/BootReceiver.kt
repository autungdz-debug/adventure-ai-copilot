package com.adventure.copilot.service

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import com.adventure.copilot.MainActivity

class BootReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val action = intent.action ?: return
        if (action == Intent.ACTION_BOOT_COMPLETED || action == Intent.ACTION_POWER_CONNECTED) {
            val prefs = context.getSharedPreferences("copilot_prefs", Context.MODE_PRIVATE)
            val standaloneAutoStart = prefs.getBoolean("standalone_autostart", false)
            if (standaloneAutoStart) {
                val launch = Intent(context, MainActivity::class.java).apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP)
                    putExtra("from_standalone_boot", true)
                }
                context.startActivity(launch)
            }
        }
    }
}
