package com.adventure.copilot.camera

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.usb.UsbConstants
import android.hardware.usb.UsbManager
import android.os.Build
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraSelector

data class ExternalCameraStatus(
    val usbUvcConnected: Boolean,
    val camera2ExternalId: String?,
    val statusLabel: String
)

object ExternalCameraHelper {

    fun probe(context: Context): ExternalCameraStatus {
        val usbConnected = hasUsbUvcDevice(context)
        val extId = findExternalCamera2Id(context)
        val label = when {
            extId != null -> "UVC Cam #$extId"
            usbConnected -> "USB UVC (Chưa mở Camera2)"
            else -> "Cam máy"
        }
        return ExternalCameraStatus(
            usbUvcConnected = usbConnected,
            camera2ExternalId = extId,
            statusLabel = label
        )
    }

    fun hasUsbUvcDevice(context: Context): Boolean {
        val usbManager = context.getSystemService(Context.USB_SERVICE) as? UsbManager ?: return false
        return usbManager.deviceList.values.any { device ->
            (0 until device.interfaceCount).any { idx ->
                val cls = device.getInterface(idx).interfaceClass
                cls == UsbConstants.USB_CLASS_VIDEO || cls == UsbConstants.USB_CLASS_MISC
            }
        }
    }

    fun findExternalCamera2Id(context: Context): String? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.P) return null
        val cm = context.getSystemService(Context.CAMERA_SERVICE) as? CameraManager ?: return null
        return try {
            cm.cameraIdList.firstOrNull { id ->
                val chars = cm.getCameraCharacteristics(id)
                chars.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_EXTERNAL
            }
        } catch (_: Throwable) {
            null
        }
    }

    @OptIn(ExperimentalCamera2Interop::class)
    fun buildExternalSelector(cameraId: String): CameraSelector {
        return CameraSelector.Builder()
            .addCameraFilter { infos ->
                infos.filter { info ->
                    try {
                        Camera2CameraInfo.from(info).cameraId == cameraId
                    } catch (_: Throwable) {
                        false
                    }
                }
            }
            .build()
    }
}
