package com.adventure.copilot.sensors

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Bundle
import android.os.Looper
import androidx.core.content.ContextCompat
import kotlin.math.max
import kotlin.math.roundToInt

data class AdaptiveThresholds(
    val dangerDistM: Float,
    val cautionDistM: Float,
    val isStationary: Boolean
)

/**
 * Pure JVM-testable speed & dynamic Time-To-Collision (TTC) math for motorcycle ADAS.
 */
object SpeedDynamicsCalculator {
    const val STATIONARY_SPEED_MPS = 1.15f // ~4.1 km/h

    fun isStationaryOrCreeping(egoSpeedMps: Float, hasGpsFix: Boolean): Boolean =
        hasGpsFix && egoSpeedMps < STATIONARY_SPEED_MPS

    fun computeDynamicTtcSeconds(
        distanceMeters: Float,
        egoSpeedMps: Float,
        relativeClosingMps: Float? = null
    ): Float {
        if (distanceMeters <= 0f) return 0f
        val closing = when {
            relativeClosingMps != null && relativeClosingMps > 0.4f -> relativeClosingMps
            egoSpeedMps >= 1.2f -> egoSpeedMps
            else -> 0f
        }
        if (closing <= 0.1f) return 99.0f
        return (distanceMeters / closing).coerceIn(0.1f, 99.0f)
    }

    fun adaptiveThresholds(egoSpeedMps: Float, hasGpsFix: Boolean): AdaptiveThresholds {
        val v = max(0f, egoSpeedMps)
        val dangerDist = (4.0f + v * 0.75f).coerceIn(5.0f, 18.0f)
        val cautionDist = (12.0f + v * 1.90f).coerceIn(15.0f, 45.0f)
        return AdaptiveThresholds(
            dangerDistM = dangerDist,
            cautionDistM = cautionDist,
            isStationary = isStationaryOrCreeping(v, hasGpsFix)
        )
    }

    fun formatSpeedKmh(speedMps: Float): Int = (max(0f, speedMps) * 3.6f).roundToInt()
}

class GpsSpeedMonitor(private val context: Context) {

    @Volatile var latitude: Double = 0.0
        private set
    @Volatile var longitude: Double = 0.0
        private set
    @Volatile var speedMps: Float = 0f
        private set
    @Volatile var hasGpsFix: Boolean = false
        private set
    @Volatile var lastFixTimeMs: Long = 0L
        private set

    private var prevLocation: Location? = null
    private var listening = false

    private val locationManager: LocationManager?
        get() = context.getSystemService(Context.LOCATION_SERVICE) as? LocationManager

    private val listener = object : LocationListener {
        override fun onLocationChanged(location: Location) {
            updateFromLocation(location)
        }

        @Deprecated("Deprecated in Android API 29")
        override fun onStatusChanged(provider: String?, status: Int, extras: Bundle?) {
        }

        override fun onProviderEnabled(provider: String) {
        }

        override fun onProviderDisabled(provider: String) {
        }
    }

    private fun updateFromLocation(loc: Location) {
        val now = System.currentTimeMillis()
        latitude = loc.latitude
        longitude = loc.longitude
        lastFixTimeMs = now
        hasGpsFix = true

        val computedSpeed = if (loc.hasSpeed() && loc.speed >= 0f) {
            loc.speed
        } else {
            val prev = prevLocation
            if (prev != null && loc.time > prev.time) {
                val dtSec = (loc.time - prev.time) / 1000f
                val distM = prev.distanceTo(loc)
                if (dtSec in 0.2f..10.0f && distM <= dtSec * 50f) distM / dtSec else 0f
            } else {
                0f
            }
        }
        // Smooth jitter lightly with EMA
        speedMps = if (computedSpeed < 0.4f) 0f else (0.6f * computedSpeed + 0.4f * speedMps)
        prevLocation = loc
    }

    @SuppressLint("MissingPermission")
    fun start() {
        if (listening) return
        val hasFine = ContextCompat.checkSelfPermission(
            context,
            Manifest.permission.ACCESS_FINE_LOCATION
        ) == PackageManager.PERMISSION_GRANTED
        val hasCoarse = ContextCompat.checkSelfPermission(
            context,
            Manifest.permission.ACCESS_COARSE_LOCATION
        ) == PackageManager.PERMISSION_GRANTED
        if (!hasFine && !hasCoarse) return

        val lm = locationManager ?: return
        try {
            val lastGps = lm.getLastKnownLocation(LocationManager.GPS_PROVIDER)
            val lastNet = lm.getLastKnownLocation(LocationManager.NETWORK_PROVIDER)
            val best = lastGps ?: lastNet
            if (best != null && (System.currentTimeMillis() - best.time) < 60_000L) {
                latitude = best.latitude
                longitude = best.longitude
                hasGpsFix = true
                lastFixTimeMs = System.currentTimeMillis()
                if (best.hasSpeed()) speedMps = best.speed
            }
            if (lm.isProviderEnabled(LocationManager.GPS_PROVIDER)) {
                lm.requestLocationUpdates(LocationManager.GPS_PROVIDER, 1000L, 1.0f, listener, Looper.getMainLooper())
            }
            if (lm.isProviderEnabled(LocationManager.NETWORK_PROVIDER)) {
                lm.requestLocationUpdates(LocationManager.NETWORK_PROVIDER, 3000L, 5.0f, listener, Looper.getMainLooper())
            }
            listening = true
        } catch (_: Throwable) {
        }
    }

    fun stop() {
        if (!listening) return
        listening = false
        try {
            locationManager?.removeUpdates(listener)
        } catch (_: Throwable) {
        }
    }

    fun isFixFresh(): Boolean = hasGpsFix && (System.currentTimeMillis() - lastFixTimeMs) < 15_000L

    fun speedKmh(): Int = SpeedDynamicsCalculator.formatSpeedKmh(if (isFixFresh()) speedMps else 0f)

    fun gpsLabel(): String {
        val hasFine = ContextCompat.checkSelfPermission(
            context,
            Manifest.permission.ACCESS_FINE_LOCATION
        ) == PackageManager.PERMISSION_GRANTED
        if (!hasFine) return "GPS: Chưa cấp quyền"
        if (!hasGpsFix) return "GPS: Đang dò"
        return "GPS: ${"%.4f".format(latitude)}, ${"%.4f".format(longitude)}"
    }
}
