// Two DC motors that a policy on your PC drives by speed. They stop when nothing drives them.
#include <RLMesh.h>
#include <WiFi.h>

const char* kWifi = "your-wifi";
const char* kPassword = "your-password";
const char* kAddress = "192.168.1.20:7447#secret.hostkey";  // `rlmesh host` prints it
const char* kName = "cart-1";

const float kTopSpeed = 10;  // rad/s at full power

// Free pins on a classic ESP32. Pick others for another board.
const int kLeftForward = 18, kLeftBack = 19;
const int kRightForward = 21, kRightBack = 22;

rlmesh::Robot robot;
auto wheels = robot.add("wheels", rlmesh::Joints<2>{
                                      .names = {"left", "right"},
                                      .hz = 50,
                                      .command = rlmesh::Command::Velocity,
                                      .limits = {{-kTopSpeed, kTopSpeed}, {-kTopSpeed, kTopSpeed}},
                                  });

// An H-bridge takes the power on one pin to turn forward, on the other to turn back.
void writeMotor(int forward, int back, float speed) {
  int power = int(fabsf(speed) / kTopSpeed * 255);
  analogWrite(forward, speed > 0 ? power : 0);
  analogWrite(back, speed < 0 ? power : 0);
}

void writeWheels(float left, float right) {
  writeMotor(kLeftForward, kLeftBack, left);
  writeMotor(kRightForward, kRightBack, right);
}

void setup() {
  writeWheels(0, 0);  // Before anything that can wait.
  Serial.begin(115200);

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(kWifi, kPassword);
  while (WiFi.status() != WL_CONNECTED) delay(100);

  robot.log(Serial);
  robot.begin(kAddress, kName);
  enableLoopWDT();  // A sketch that hangs resets, and the first line stops the wheels.
}

void loop() {
  robot.poll();
  if (auto speed = wheels.due()) {  // 50 times a second, zero when nothing drives them
    writeWheels((*speed)[0], (*speed)[1]);
    wheels.publish(*speed);  // With encoders, publish the speed they read.
  }
}
