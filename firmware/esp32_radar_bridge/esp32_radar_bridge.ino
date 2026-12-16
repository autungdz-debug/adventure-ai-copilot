/*
 * Adventure AI Copilot - ESP32 mmWave Radar (HLK-LD2450) -> BLE Bridge
 * Gui du lieu muc tieu vat can theo chuan:
 *   RADAR:<id>:<dist_m>:<speed_mps>:<angle_deg>;...
 * Ket noi BLE voi App Android tren Redmi Note 12 Pro 4G (Nordic UART Service).
 */

#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>
#include <HardwareSerial.h>
#include <math.h>

#define SERVICE_UUID        "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
#define CHARACTERISTIC_TX   "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"

// Dat true neu dung du lieu gia lap de test ket noi BLE khi chua cam module HLK-LD2450
#define DEMO_SIMULATION_MODE false

HardwareSerial RadarSerial(2); // RX=GPIO16, TX=GPIO17
BLECharacteristic *pTxCharacteristic = nullptr;
bool deviceConnected = false;

class ServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer *pServer) override { deviceConnected = true; }
  void onDisconnect(BLEServer *pServer) override {
    deviceConnected = false;
    pServer->getAdvertising()->start();
  }
};

void sendFusionLine(const String &line) {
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
        String out = "RADAR:";
        bool hasTarget = false;
        for (int t = 0; t < 3; t++) {
          int off = 4 + t * 8;
          int16_t rawX = (int16_t)(buf[off] | (buf[off + 1] << 8));
          int16_t rawY = (int16_t)(buf[off + 2] | (buf[off + 3] << 8));
          int16_t rawSpd = (int16_t)(buf[off + 4] | (buf[off + 5] << 8));
          uint16_t res = (uint16_t)(buf[off + 6] | (buf[off + 7] << 8));
          if (res == 0) continue;

          // HLK-LD2450 signed bit encoding (bit 15 = 1 means positive)
          float xMm = (rawX & 0x8000) ? (rawX & 0x7FFF) : -(rawX & 0x7FFF);
          float yMm = (rawY & 0x8000) ? (rawY & 0x7FFF) : -(rawY & 0x7FFF);
          float spdCmS = (rawSpd & 0x8000) ? (rawSpd & 0x7FFF) : -(rawSpd & 0x7FFF);

          float distM = sqrtf(xMm * xMm + yMm * yMm) / 1000.0f;
          float speedMps = spdCmS / 100.0f;
          float angleDeg = atan2f(xMm, yMm) * 180.0f / PI;

          if (hasTarget) out += ";";
          out += String(t + 1) + ":" + String(distM, 2) + ":" + String(speedMps, 2) + ":" + String(angleDeg, 1);
          hasTarget = true;
        }
        if (hasTarget) {
          sendFusionLine(out);
        }
      }
    }
  }
}

void setup() {
  Serial.begin(115200);
  RadarSerial.begin(256000, SERIAL_8N1, 16, 17);

  BLEDevice::init("Copilot-Radar");
  BLEServer *pServer = BLEDevice::createServer();
  pServer->setCallbacks(new ServerCallbacks());

  BLEService *pService = pServer->createService(SERVICE_UUID);
  pTxCharacteristic = pService->createCharacteristic(
      CHARACTERISTIC_TX,
      BLECharacteristic::PROPERTY_NOTIFY
  );
  pTxCharacteristic->addDescriptor(new BLE2902());
  pService->start();

  BLEAdvertising *pAdvertising = BLEDevice::getAdvertising();
  pAdvertising->addServiceUUID(SERVICE_UUID);
  pAdvertising->start();
  Serial.println("Copilot-Radar BLE ready.");
}

void loop() {
  if (DEMO_SIMULATION_MODE) {
    static unsigned long lastMs = 0;
    if (millis() - lastMs >= 100) {
      lastMs = millis();
      float t = millis() / 1000.0f;
      float d = 4.0f + 3.0f * sinf(t);
      sendFusionLine("RADAR:1:" + String(d, 2) + ":-3.5:1.5");
    }
  } else {
    parseLd2450AndSend();
  }
}
