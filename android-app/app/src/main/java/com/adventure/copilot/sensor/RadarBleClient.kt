package com.adventure.copilot.sensor

import android.annotation.SuppressLint
import android.bluetooth.BluetoothAdapter
import android.bluetooth.BluetoothDevice
import android.bluetooth.BluetoothGatt
import android.bluetooth.BluetoothGattCallback
import android.bluetooth.BluetoothGattCharacteristic
import android.bluetooth.BluetoothGattDescriptor
import android.bluetooth.BluetoothManager
import android.bluetooth.BluetoothProfile
import android.bluetooth.le.ScanCallback
import android.bluetooth.le.ScanFilter
import android.bluetooth.le.ScanResult
import android.bluetooth.le.ScanSettings
import android.content.Context
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.ParcelUuid
import java.util.UUID

class RadarBleClient(
    private val context: Context,
    private val onStatusChanged: (connected: Boolean, statusText: String) -> Unit,
    private val onTargetsReceived: (List<RadarTarget>) -> Unit
) {

    companion object {
        val SERVICE_UUID: UUID = UUID.fromString("6E400001-B5A3-F393-E0A9-E50E24DCCA9E")
        val CHAR_TX_UUID: UUID = UUID.fromString("6E400003-B5A3-F393-E0A9-E50E24DCCA9E")
        val CCCD_UUID: UUID = UUID.fromString("00002902-0000-1000-8000-00805f9b34fb")
    }

    private val handler = Handler(Looper.getMainLooper())
    private var gatt: BluetoothGatt? = null
    private var scanning = false
    @Volatile var isConnected: Boolean = false
        private set

    private val bluetoothAdapter: BluetoothAdapter?
        get() = (context.getSystemService(Context.BLUETOOTH_SERVICE) as? BluetoothManager)?.adapter

    @SuppressLint("MissingPermission")
    fun startConnect() {
        val adapter = bluetoothAdapter
        if (adapter == null || !adapter.isEnabled) {
            onStatusChanged(false, "Hãy bật Bluetooth trước")
            return
        }
        if (scanning) return

        val scanner = adapter.bluetoothLeScanner
        if (scanner == null) {
            onStatusChanged(false, "Thiết bị không hỗ trợ BLE")
            return
        }

        scanning = true
        onStatusChanged(false, "Đang tìm Copilot-Radar...")

        val filters = listOf(
            ScanFilter.Builder().setServiceUuid(ParcelUuid(SERVICE_UUID)).build(),
            ScanFilter.Builder().setDeviceName("Copilot-Radar").build()
        )
        val settings = ScanSettings.Builder()
            .setScanMode(ScanSettings.SCAN_MODE_LOW_LATENCY)
            .build()

        scanner.startScan(filters, settings, scanCallback)
        handler.postDelayed({
            if (scanning) {
                stopScan()
                if (!isConnected) {
                    onStatusChanged(false, "Không thấy Radar BLE (dùng giả lập)")
                }
            }
        }, 10_000L)
    }

    @SuppressLint("MissingPermission")
    private fun stopScan() {
        if (!scanning) return
        scanning = false
        try {
            bluetoothAdapter?.bluetoothLeScanner?.stopScan(scanCallback)
        } catch (_: Throwable) {
        }
    }

    private val scanCallback = object : ScanCallback() {
        @SuppressLint("MissingPermission")
        override fun onScanResult(callbackType: Int, result: ScanResult) {
            stopScan()
            connectDevice(result.device)
        }

        override fun onScanFailed(errorCode: Int) {
            scanning = false
            onStatusChanged(false, "Lỗi quét BLE ($errorCode)")
        }
    }

    private var servicesDiscovered = false

    @SuppressLint("MissingPermission")
    private fun connectDevice(device: BluetoothDevice) {
        onStatusChanged(false, "Đang kết nối ${device.name ?: "Radar"}...")
        servicesDiscovered = false
        gatt?.close()
        gatt = device.connectGatt(context, false, gattCallback)
    }

    private val gattCallback = object : BluetoothGattCallback() {
        @SuppressLint("MissingPermission")
        override fun onConnectionStateChange(g: BluetoothGatt, status: Int, newState: Int) {
            if (newState == BluetoothProfile.STATE_CONNECTED) {
                isConnected = true
                servicesDiscovered = false
                onStatusChanged(true, "Đã nối Radar BLE")
                if (!g.requestMtu(185)) {
                    servicesDiscovered = true
                    g.discoverServices()
                }
            } else if (newState == BluetoothProfile.STATE_DISCONNECTED) {
                isConnected = false
                servicesDiscovered = false
                onStatusChanged(false, "Mất kết nối Radar BLE")
                onTargetsReceived(emptyList())
            }
        }

        @SuppressLint("MissingPermission")
        override fun onMtuChanged(g: BluetoothGatt, mtu: Int, status: Int) {
            if (!servicesDiscovered) {
                servicesDiscovered = true
                g.discoverServices()
            }
        }

        @SuppressLint("MissingPermission")
        override fun onServicesDiscovered(g: BluetoothGatt, status: Int) {
            val svc = g.getService(SERVICE_UUID) ?: return
            val tx = svc.getCharacteristic(CHAR_TX_UUID) ?: return
            g.setCharacteristicNotification(tx, true)
            val desc = tx.getDescriptor(CCCD_UUID)
            if (desc != null) {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    g.writeDescriptor(desc, BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE)
                } else {
                    @Suppress("DEPRECATION")
                    desc.value = BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE
                    @Suppress("DEPRECATION")
                    g.writeDescriptor(desc)
                }
            }
        }

        @Deprecated("Deprecated in Java")
        override fun onCharacteristicChanged(
            g: BluetoothGatt,
            characteristic: BluetoothGattCharacteristic
        ) {
            @Suppress("DEPRECATION")
            val raw = characteristic.value?.toString(Charsets.UTF_8) ?: return
            val parsed = SensorFusionEngine.parseRadarPacket(raw)
            if (parsed.isNotEmpty()) {
                onTargetsReceived(parsed)
            }
        }

        override fun onCharacteristicChanged(
            g: BluetoothGatt,
            characteristic: BluetoothGattCharacteristic,
            value: ByteArray
        ) {
            val raw = value.toString(Charsets.UTF_8)
            val parsed = SensorFusionEngine.parseRadarPacket(raw)
            if (parsed.isNotEmpty()) {
                onTargetsReceived(parsed)
            }
        }
    }

    @SuppressLint("MissingPermission")
    fun disconnect() {
        stopScan()
        isConnected = false
        gatt?.disconnect()
        gatt?.close()
        gatt = null
        onTargetsReceived(emptyList())
        onStatusChanged(false, "Radar: Giả lập từ Camera")
    }
}
