/*
  Solar PV AI - ESP32 sensor node
  --------------------------------
  Reads PV + inverter sensors, sends batches of readings to the backend over MQTT,
  and shows the AI status sent back by the backend (LEDs + Serial).

  Libraries (Arduino Library Manager):
    PubSubClient (Nick O'Leary), ArduinoJson (Benoit Blanchon, v7),
    OneWire, DallasTemperature

  Topics:
    solarpv/<DEVICE_ID>/telemetry   ESP32 -> backend   {"device_id","seq","samples":[{...}]}
    solarpv/<DEVICE_ID>/status      backend -> ESP32   {"status","label","health","band"}

  Field names in each sample (the backend maps them to the model's signals):
    vpv  PV voltage (V)        ipv  PV current (A)
    vac  AC voltage RMS (V)    iac  AC current RMS (A)    freq  AC frequency (Hz)
    temp panel temperature (C) irr  irradiance (W/m2)

  !! SAFETY: AC measurements must go through isolated, rated sensor modules
     (e.g. ZMPT101B, SCT-013 / isolated Hall sensor). Never wire mains to the ESP32.
  !! All CAL_* constants below are placeholders - calibrate against a multimeter.
*/
#include <WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <OneWire.h>
#include <DallasTemperature.h>

// ---------------- user configuration ----------------
const char* WIFI_SSID     = "YOUR_WIFI";
const char* WIFI_PASS     = "YOUR_PASSWORD";
const char* MQTT_HOST     = "192.168.1.10";   // PC running the broker / backend
const uint16_t MQTT_PORT  = 1883;
const char* MQTT_USER     = "";               // set when the broker requires login
const char* MQTT_PASS_    = "";
const char* DEVICE_ID     = "node-01";
const int   BATCH_SIZE    = 20;               // samples per MQTT message

// ---------------- pins ----------------
const int PIN_VPV   = 34;   // PV voltage divider output
const int PIN_IPV   = 35;   // DC current sensor output
const int PIN_VAC   = 32;   // isolated AC voltage sensor (biased at mid-supply)
const int PIN_IAC   = 33;   // isolated AC current sensor (biased at mid-supply)
const int PIN_IRR   = 39;   // irradiance sensor / reference cell amplifier
const int PIN_ZC    = 27;   // zero-crossing detector (digital, for frequency)
const int PIN_DS18  = 4;    // DS18B20 data
const int LED_OK = 25, LED_WARN = 26, LED_FAULT = 14;

// ---------------- calibration (placeholders) ----------------
const float ADC_REF = 3.3, ADC_MAX = 4095.0;
const float CAL_VPV = 11.0;        // divider ratio, e.g. (R1+R2)/R2
const float CAL_IPV_OFFSET = 1.65, CAL_IPV_SENS = 0.066;   // V at 0 A, V per A (ACS712-30A on 3.3V scale)
const float CAL_VAC = 250.0;       // RMS volts per RMS ADC volt (from calibration)
const float CAL_IAC = 10.0;        // RMS amps per RMS ADC volt
const float CAL_IRR = 400.0;       // W/m2 per volt

WiFiClient net;
PubSubClient mqtt(net);
OneWire oneWire(PIN_DS18);
DallasTemperature ds18(&oneWire);

volatile uint32_t zcCount = 0;
void IRAM_ATTR onZeroCross() { zcCount++; }

float volts(int pin) { return analogRead(pin) * ADC_REF / ADC_MAX; }

// RMS of an AC sensor over ~2 mains cycles (40 ms at 50 Hz)
float acRms(int pin, float scale) {
  const int N = 400;
  float sum = 0, sum2 = 0;
  for (int i = 0; i < N; i++) {
    float v = volts(pin);
    sum += v; sum2 += v * v;
    delayMicroseconds(100);
  }
  float mean = sum / N;
  float var = sum2 / N - mean * mean;          // removes the DC bias
  return sqrtf(var > 0 ? var : 0) * scale;
}

float frequency() {                             // counts rising edges for 200 ms
  zcCount = 0;
  uint32_t t0 = millis();
  delay(200);
  return zcCount / ((millis() - t0) / 1000.0);
}

// ---------------- status from backend ----------------
void onMessage(char* topic, byte* payload, unsigned int len) {
  JsonDocument doc;
  if (deserializeJson(doc, payload, len)) return;
  const char* status = doc["status"] | "";
  float health = doc["health"] | -1.0;
  Serial.printf("AI status: %s | %s | health %.1f\n", status, (const char*)(doc["label"] | ""), health);
  digitalWrite(LED_OK,    strcmp(status, "Normal") == 0);
  digitalWrite(LED_FAULT, strcmp(status, "Fault") == 0);
  digitalWrite(LED_WARN,  strcmp(status, "Normal") != 0 && strcmp(status, "Fault") != 0);
}

void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) { delay(500); Serial.print("."); }
  Serial.printf("\nWi-Fi OK, IP %s\n", WiFi.localIP().toString().c_str());
}

void connectMqtt() {
  while (!mqtt.connected()) {
    String cid = String("esp32-") + DEVICE_ID;
    bool ok = strlen(MQTT_USER) ? mqtt.connect(cid.c_str(), MQTT_USER, MQTT_PASS_) : mqtt.connect(cid.c_str());
    if (ok) {
      mqtt.subscribe((String("solarpv/") + DEVICE_ID + "/status").c_str());
      Serial.println("MQTT connected");
    } else {
      Serial.printf("MQTT failed rc=%d, retrying\n", mqtt.state());
      delay(2000);
    }
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_OK, OUTPUT); pinMode(LED_WARN, OUTPUT); pinMode(LED_FAULT, OUTPUT);
  pinMode(PIN_ZC, INPUT);
  attachInterrupt(digitalPinToInterrupt(PIN_ZC), onZeroCross, RISING);
  analogSetAttenuation(ADC_11db);
  ds18.begin();
  ds18.setWaitForConversion(false);
  connectWifi();
  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setBufferSize(4096);
  mqtt.setCallback(onMessage);
}

uint32_t seq = 0;

void loop() {
  if (WiFi.status() != WL_CONNECTED) connectWifi();
  if (!mqtt.connected()) connectMqtt();

  JsonDocument doc;
  doc["device_id"] = DEVICE_ID;
  doc["seq"] = seq++;
  JsonArray samples = doc["samples"].to<JsonArray>();

  ds18.requestTemperatures();
  float freq = frequency();                     // slow quantity: once per batch
  float temp = ds18.getTempCByIndex(0);         // -127 = sensor error -> backend flags it

  for (int i = 0; i < BATCH_SIZE; i++) {
    JsonObject s = samples.add<JsonObject>();
    s["vpv"]  = volts(PIN_VPV) * CAL_VPV;
    s["ipv"]  = (volts(PIN_IPV) - CAL_IPV_OFFSET) / CAL_IPV_SENS;
    s["vac"]  = acRms(PIN_VAC, CAL_VAC);
    s["iac"]  = acRms(PIN_IAC, CAL_IAC);
    s["freq"] = freq;
    s["temp"] = temp;
    s["irr"]  = volts(PIN_IRR) * CAL_IRR;
    mqtt.loop();
  }

  char buf[4096];
  size_t n = serializeJson(doc, buf, sizeof(buf));
  String topic = String("solarpv/") + DEVICE_ID + "/telemetry";
  if (!mqtt.publish(topic.c_str(), (const uint8_t*)buf, n)) Serial.println("publish failed");
  mqtt.loop();
}
