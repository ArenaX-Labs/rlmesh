#include <RLMesh.h>
#include <WiFi.h>

#if defined(ARDUINO_PARTITION_default)
#error "RLMesh examples: select Tools > Partition Scheme > Minimal SPIFFS and keep the bundled partitions.csv"
#endif

const char* kSsid = "your-wifi";
const char* kPassword = "your-password";

const int kPanPin = 18;
const int kTiltPin = 19;
const int kEstopPin = -1;
#if defined(CONFIG_IDF_TARGET_ESP32C6)
const int kBootPin = 9;
#else
const int kBootPin = 0;
#endif
const uint32_t kPeriodUs = 20000;

const char* const kPhases[] = {"reading the host",
                               "handshake",
                               "attaching",
                               "declaring parts",
                               "running",
                               "retrying",
                               "waiting for a run (lobby)",
                               "stopped: another board has its name"};
const char* const kFaults[] = {
    "",
    "no reply from the host",
    "the handshake failed: the address's key isn't this host's",
    "refused by the host",
    "lost the host",
    "internal error",
};

rlmesh::Provisioning provisioning;
rlmesh::Robot robot;
auto servos = robot.add("servos", rlmesh::Joints<2>{
                                      .names = {"pan", "tilt"},
                                      .hz = 50,
                                      .command = rlmesh::Command::Position,
                                      .safe = rlmesh::Safe::Hold,
                                      .limits = {{-0.6, 0.6}, {-0.4, 0.4}},
                                  });
uint32_t bootHeldSince = 0;
std::array<float, 2> target = {0, 0};
uint8_t lastPhase = 255;
uint32_t lastReport = 0;
uint8_t lastRefusal = 0;
uint64_t lastRefused = 0;
uint32_t lastRefusalReport = 0;
uint64_t lastDropped = 0;
uint32_t lastDroppedCheck = 0;
uint64_t nextTick = 0;

void writeServo(int pin, float rad) {
  float us = 1500.0f + rad * (1000.0f / 1.5708f);
  ledcWrite(pin, uint32_t(us * 16384.0f / 20000.0f));
}

void setup() {
  Serial.setTxBufferSize(2048);
  Serial.begin(115200);
  delay(1000);
  ledcAttach(kPanPin, 50, 14);
  ledcAttach(kTiltPin, 50, 14);
  writeServo(kPanPin, 0);
  writeServo(kTiltPin, 0);
  if (kEstopPin >= 0) pinMode(kEstopPin, INPUT_PULLUP);
  pinMode(kBootPin, INPUT_PULLUP);

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(kSsid, kPassword);
  Serial.printf("Wi-Fi: joining %s", kSsid);
  while (WiFi.status() != WL_CONNECTED) {
    delay(250);
    Serial.print('.');
  }
  Serial.printf(" %s\n", WiFi.localIP().toString().c_str());
  if (!provisioning.begin()) Serial.println("NVS failed: no device key");
  join();
}

void join() {
  bool latched = robot.estopLatched();
  bool ok = robot.begin(provisioning);
  if (latched) robot.estop("e-stop latched before a new home");
  if (!provisioning.provisioned()) {
    Serial.println("not provisioned: rlmesh devices provision --port <this port> --name gimbal-3");
  } else if (!ok) {
    Serial.println("the robot did not start");
  }
}

void report() {
  rlmesh_device_robot_status_t s = robot.status();
  if (s.phase != lastPhase) {
    lastPhase = s.phase;
    Serial.printf("%8lu ms  %s%s", (unsigned long)millis(), s.in_run ? "run: " : "",
                  kPhases[s.phase < 8 ? s.phase : 5]);
    if (s.fault != 0 && s.fault < 6) {
      Serial.printf(" (last: %s", kFaults[s.fault]);
      if (s.fault == 3) Serial.printf(", status %u", s.refused_status);
      Serial.print(')');
    }
    Serial.println();
  }
  if (s.last_refusal != lastRefusal ||
      (s.chunks_refused != lastRefused && millis() - lastRefusalReport > 5000)) {
    lastRefusal = s.last_refusal;
    lastRefused = s.chunks_refused;
    lastRefusalReport = millis();
    robot.printRefusals(Serial);
  }
  if (millis() - lastDroppedCheck > 5000) {
    lastDroppedCheck = millis();
    uint64_t dropped = 0;
    for (uint8_t what = 0; what < 4; ++what) {
      for (uint8_t code = 1; code <= RLMESH_DEVICE_DROPPED; ++code) {
        dropped += robot.dropped(what, code);
      }
    }
    if (dropped != lastDropped) {
      lastDropped = dropped;
      robot.printDropped(Serial);
    }
  }
  if (robot.running() && millis() - lastReport > 5000) {
    lastReport = millis();
    Serial.printf("  mode %u, epoch %llu, %llu chunks, %llu echoes, e-stop %u, heap %lu\n", s.mode,
                  (unsigned long long)s.epoch, (unsigned long long)s.chunks_accepted,
                  (unsigned long long)s.echoes, s.estop, (unsigned long)ESP.getFreeHeap());
    uint64_t sealed, signedViews, droppedViews;
    robot.viewCounts(sealed, signedViews, droppedViews);
    Serial.printf("  views: %llu sealed, %llu signed, %llu dropped\n", (unsigned long long)sealed,
                  (unsigned long long)signedViews, (unsigned long long)droppedViews);
    robot.printChunkTiming(Serial, robot.part("servos"));
    robot.printDatagram(Serial);
  }
}

void estopButton() {
  bool pressed = kEstopPin >= 0 && digitalRead(kEstopPin) == HIGH;
  if (pressed && !robot.estopLatched()) {
    robot.estop("e-stop button");
    Serial.println("e-stop latched");
  }
  bool boot = digitalRead(kBootPin) == LOW;
  if (!boot) {
    bootHeldSince = 0;
  } else if (bootHeldSince == 0) {
    bootHeldSince = millis();
  } else if (millis() - bootHeldSince > 2000 && robot.estopLatched()) {
    if (pressed) {
      Serial.println("release the e-stop button first");
    } else {
      robot.clearEstop();
      Serial.println("e-stop cleared: disarm and arm the session to drive again");
    }
    bootHeldSince = 0;
  }
}

void loop() {
  if (provisioning.poll(Serial)) {
    Serial.println("provisioned");
    join();
  }
  robot.poll();
  estopButton();
  report();
  uint64_t now = rlmesh::esp32::nowUs();
  if (!robot.running() || now < nextTick) return;
  nextTick = now + kPeriodUs;
  if (auto command = servos.due()) {
    target = *command;
    writeServo(kPanPin, target[0]);
    writeServo(kTiltPin, target[1]);
  }
  servos.publish(target);
}
