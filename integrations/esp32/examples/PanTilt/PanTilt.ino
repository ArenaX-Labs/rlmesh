// Two hobby servos, pan and tilt, that a policy on your PC points.
#include <RLMesh.h>
#include <WiFi.h>

const char* kWifi = "your-wifi";
const char* kPassword = "your-password";
const char* kAddress = "192.168.1.20:7447#secret.hostkey";  // `rlmesh host` prints it
const char* kName = "gimbal-1";

// Free pins on a classic ESP32. Pick others for another board.
const int kPanPin = 18;
const int kTiltPin = 19;

rlmesh::Robot robot;
auto servos = robot.add("servos", rlmesh::Joints<2>{
                                      .names = {"pan", "tilt"},
                                      .hz = 50,
                                      .command = rlmesh::Command::Position,
                                      .limits = {{-0.6, 0.6}, {-0.4, 0.4}},
                                  });

// A servo takes a 1.5 ms pulse at its centre, 1 ms more or less for a right angle.
void writeServo(int pin, float radians) {
  float ms = 1.5f + radians / HALF_PI;
  ledcWrite(pin, uint32_t(ms / 20 * (1 << 14)));
}

void setup() {
  Serial.begin(115200);
  ledcAttach(kPanPin, 50, 14);
  ledcAttach(kTiltPin, 50, 14);

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(kWifi, kPassword);
  while (WiFi.status() != WL_CONNECTED) delay(100);

  robot.log(Serial);
  robot.begin(kAddress, kName);
}

void loop() {
  robot.poll();
  if (auto angle = servos.due()) {  // 50 times a second
    writeServo(kPanPin, (*angle)[0]);
    writeServo(kTiltPin, (*angle)[1]);
    servos.publish(*angle);
  }
}
