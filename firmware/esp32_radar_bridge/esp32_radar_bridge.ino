/*
 * Adventure AI Copilot - ESP32 mmWave Radar (HLK-LD2450) + Optional VL53L5CX ToF -> BLE Bridge
 * Protocol V2 (default):
 *   RADAR_V2:<ts_ms>:<tof_min_m>:<crc8_hex>|<id>:<dist_m>:<speed_mps>:<angle_deg>;...
 * Legacy V1 compatible:
 *   RADAR:<id>:<dist_m>:<speed_mps>:<angle_deg>;...
 */

#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>
#include <HardwareSerial.h>
#include <Wire.h>
#include <math.h>

#define SERVICE_UUID        "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
#define CHARACTERISTIC_TX   "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"

// Set true for bench testing BLE before soldering HLK-LD2450
#define DEMO_SIMULATION_MODE false
// Set true to send checksum-protected RADAR_V2 packets
#define USE_RADAR_V2 true
// Set true when SparkFun/ST VL53L5CX ToF library is installed and wired on I2C (SDA=21, SCL=22)
#define ENABLE_VL53L5CX false

#if ENABLE_VL53L5CX
#include <SparkFun_VL53L5CX_Library.h>
SparkFun_VL53L5CX tofSensor;
VL53L5CX_ResultsData tofData;
bool tofReady = false;
#endif

HardwareSerial RadarSerial(2); // RX=GPIO16, TX=GPIO17
BLECharacteristic *pTxCharacteristic = nullptr;
BLEServer *pBleServer = nullptr;
bool deviceConnected = false;
float latestTofMinM = 9.99f;

class ServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer *pServer) override {
    deviceConnected = true;
  }
  void onDisconnect(BLEServer *pServer) override {
    deviceConnected = false;
    delay(80);
    pServer->getAdvertising()->start();
  }
};

uint8_t computeXorChecksum(const String &payload) {
  uint8_t x = 0;
  for (size_t i = 0; i < payload.length(); i++) {
    x ^= (uint8_t)payload[i];
  }
  return x;
}

String toHex2(uint8_t v) {
  const char *hex = "0123456789abcdef";
  String s;
  s += hex[(v >> 4) & 0x0F];
  s += hex[v & 0x0F];
  return s;
}

void updateTofNearest() {
#if ENABLE_VL53L5CX
  if (!tofReady || !tofSensor.isDataReady()) return;
  if (tofSensor.getRangingData(&tofData)) {
    float minMm = 9990.0f;
    for (int i = 0; i < 64; i++) {
      int st = tofData.target_status[i];
      int dMm = tofData.distance_mm[i];
      if ((st == 5 || st == 9) && dMm > 150 && dMm < minMm) {
        minMm = (float)dMm;
      }
    }
    latestTofMinM = minMm / 1000.0f;
  }
#endif
}

unsigned long lastTofOnlySendMs = 0;

void sendTargetPayload(const String &targetsPayload, bool allowEmptyTofOnly = false) {
  if (targetsPayload.length() == 0 && !allowEmptyTofOnly) return;
  String line;
  if (USE_RADAR_V2) {
    uint8_t crc = computeXorChecksum(targetsPayload);
    line = "RADAR_V2:" + String(millis()) + ":" + String(latestTofMinM, 2) + ":" + toHex2(crc) + "|" + targetsPayload;
  } else {
    if (targetsPayload.length() == 0) return;
    line = "RADAR:" + targetsPayload;
  }
  Serial.println(line);
  if (deviceConnected && pTxCharacteristic != nullptr) {
    pTxCharacteristic->setValue(line.c_str());
    pTxCharacteristic->notify();
  }
}

void parseLd2450AndSend() {
  static uint8_t buf[30];
  static int idx = 0;

  while (RadarSerial.available()) {
    uint8_t b = RadarSerial.read();
    if (idx == 0 && b != 0xAA) continue;
    if (idx == 1 && b != 0xFF) { idx = 0; continue; }
    if (idx == 2 && b != 0x03) { idx = 0; continue; }
    if (idx == 3 && b != 0x00) { idx = 0; continue; }

    buf[idx++] = b;
    if (idx == 30) {
      idx = 0;
      if (buf[28] == 0x55 && buf[29] == 0xCC) {
        String payload;
        bool hasTarget = false;
        for (int t = 0; t < 3; t++) {
          int off = 4 + t * 8;
          int16_t rawX = (int16_t)(buf[off] | (buf[off + 1] << 8));
          int16_t rawY = (int16_t)(buf[off + 2] | (buf[off + 3] << 8));
          int16_t rawSpd = (int16_t)(buf[off + 4] | (buf[off + 5] << 8));
          uint16_t res = (uint16_t)(buf[off + 6] | (buf[off + 7] << 8));
          if (res == 0) continue;

          float xMm = (rawX & 0x8000) ? (rawX & 0x7FFF) : -(rawX & 0x7FFF);
          float yMm = (rawY & 0x8000) ? (rawY & 0x7FFF) : -(rawY & 0x7FFF);
          float spdCmS = (rawSpd & 0x8000) ? (rawSpd & 0x7FFF) : -(rawSpd & 0x7FFF);

          float distM = sqrtf(xMm * xMm + yMm * yMm) / 1000.0f;
          float speedMps = spdCmS / 100.0f;
          float angleDeg = atan2f(xMm, yMm) * 180.0f / PI;

          if (hasTarget) payload += ";";
          payload += String(t + 1) + ":" + String(distM, 2) + ":" + String(speedMps, 2) + ":" + String(angleDeg, 1);
          hasTarget = true;
        }
        if (hasTarget) {
          sendTargetPayload(payload);
        } else if (latestTofMinM > 0.15f && latestTofMinM < 4.0f && (millis() - lastTofOnlySendMs >= 150)) {
          lastTofOnlySendMs = millis();
          sendTargetPayload("", true);
        }
      }
    }
  }
}

void setup() {
  Serial.begin(115200);
  RadarSerial.begin(256000, SERIAL_8N1, 16, 17);

#if ENABLE_VL53L5CX
  Wire.begin(21, 22);
  Wire.setClock(400000);
  if (tofSensor.begin()) {
    tofSensor.setResolution(8 * 8);
    tofSensor.setRangingFrequency(15);
    tofSensor.startRanging();
    tofReady = true;
    Serial.println("VL53L5CX ToF ready.");
  }
#endif

  BLEDevice::init("Copilot-Radar");
  BLEDevice::setMTU(185);
  pBleServer = BLEDevice::createServer();
  pBleServer->setCallbacks(new ServerCallbacks());

  BLEService *pService = pBleServer->createService(SERVICE_UUID);
  pTxCharacteristic = pService->createCharacteristic(
      CHARACTERISTIC_TX,
      BLECharacteristic::PROPERTY_NOTIFY
  );
  pTxCharacteristic->addDescriptor(new BLE2902());
  pService->start();

  BLEAdvertising *pAdvertising = BLEDevice::getAdvertising();
  pAdvertising->addServiceUUID(SERVICE_UUID);
  pAdvertising->setScanResponse(true);
  pAdvertising->start();
  Serial.println("Copilot-Radar BLE V2 ready.");
}

void loop() {
  updateTofNearest();
  if (DEMO_SIMULATION_MODE) {
    static unsigned long lastMs = 0;
    if (millis() - lastMs >= 100) {
      lastMs = millis();
      float t = millis() / 1000.0f;
      float d = 4.5f + 2.8f * sinf(t);
      sendTargetPayload("1:" + String(d, 2) + ":-3.5:1.5");
    }
  } else {
    parseLd2450AndSend();
  }
}
