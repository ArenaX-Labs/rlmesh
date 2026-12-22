// An ESP32 as a robot in an RLMesh session, over Wi-Fi.
//
//   rlmesh::Robot robot;
//   auto wheels = robot.add("wheels", rlmesh::Joints<2>{
//                                         .names = {"left", "right"},
//                                         .hz = 50,
//                                         .command = rlmesh::Command::Velocity,
//                                     });
//
//   void loop() {
//     robot.poll();
//     if (auto speed = wheels.due()) drive(*speed);
//   }

#ifndef RLMESH_H_
#define RLMESH_H_

#include <sdkconfig.h>

#if !defined(CONFIG_IDF_TARGET_ESP32) && !defined(CONFIG_IDF_TARGET_ESP32C6) && \
    !defined(CONFIG_IDF_TARGET_ESP32S3)
#error "RLMesh runs on the classic ESP32, the ESP32-S3 and the ESP32-C6"
#endif

#if defined(ARDUINO_PARTITION_default)
#error "RLMesh needs a larger app slot: select Tools > Partition Scheme > Minimal SPIFFS"
#endif

#include <Print.h>

#include <cstring>

#include "rlmesh_device.h"
#include "rlmesh_map.h"

// The transport, opaque here: a sketch never sees zenoh-pico's headers.
struct rlmesh_zenoh_t;

namespace rlmesh {

class Robot;

namespace esp32 {
// The board's microsecond clock.
uint64_t nowUs();
// The hardware RNG, cryptographic only with the radio on: start Wi-Fi first.
int fillRandom(uint8_t* buf, size_t len);
// What the session's crypto costs on this board (rlmesh_device_timing): about a
// second, blocking.
inline int timing(rlmesh_device_timing_t& out) {
  return rlmesh_device_timing(&nowUs, &fillRandom, &out);
}
}  // namespace esp32

// What Robot::tick answers.
enum class TickResult : int {
  Ready = 1,
  Idle = 0,
  InvalidArgument = RLMESH_DEVICE_ERR_ARG,
  NotReady = RLMESH_DEVICE_ERR_NOT_READY,
};

// One part of a robot: what Robot::add returns.
template <typename T>
class Part {
 public:
  // The value to write to the hardware now, `hz` times a second, and nothing in
  // between. Always write it: it is the command while a policy drives, and what
  // the part does otherwise. A velocity or torque is then zero. A position is
  // the last one, or `start` before the first.
  std::optional<T> due();
  // Whether the last due() was no command: nothing drives the part, or it is
  // e-stopped. A position part declared Safe::Stop cuts its power here.
  bool stopped() const { return stopped_; }
  // Publishes the part's state, measured now. Call it when due() gives a value.
  // False until the robot has joined.
  bool publish(const T& value);

 private:
  friend class Robot;
  Part(Robot& robot, int index, float hz, T start, bool holds)
      : robot_(&robot),
        index_(index),
        periodUs_(hz > 0 ? uint32_t(1e6f / hz) : 1000000),
        value_(holds ? start : T{}),
        holds_(holds) {}
  Robot* robot_;
  int index_;
  uint32_t periodUs_;
  uint64_t nextUs_ = 0;
  T value_;
  bool holds_;
  bool stopped_ = true;
};

// The board as a robot in a session.
class Robot {
 public:
  Robot() = default;
  Robot(const Robot&) = delete;
  Robot& operator=(const Robot&) = delete;
  ~Robot();

  // Adds a part before begin(): a Gripper, a Joints<N> or a Custom<T>.
  template <typename P>
  Part<typename P::Value> add(const char* path, const P& part) {
    detail::write(map_, path, part);
    return Part<typename P::Value>(*this, map_.parts() - 1, part.hz, detail::first(part),
                                   detail::holds(part));
  }

  // Joins the session at `address`, as `rlmesh host` prints it
  // ("192.168.1.20:7447#secret.hostkey"), as robot `name`, and keeps it joined
  // from then on. False if the address, the name or a part is invalid: log()
  // says which.
  bool begin(const char* address, const char* name, uint32_t heartbeatMs = 50);
  // The same, with a map written by hand (authored JSON) in place of add().
  bool begin(const char* address, const char* name, const char* robotJson, uint32_t heartbeatMs);
  // Runs the robot: call it every loop().
  void poll();
  // Leaves the session, which takes a moment: write a stop before it, and keep
  // writing what due() gives after it. If the loop watchdog is on, call
  // disableLoopWDT() first. A second begin() does the same.
  void end();
  // Whether it is in the session now.
  bool joined() const { return status().phase == 4; }

  // Prints what happens to the robot, a line each: joined, lost or refused by
  // the host and why, e-stopped.
  // Call it before begin().
  void log(Print& out) { log_ = &out; }
  // Prints the counters behind the link and the loop: README, "Diagnostics".
  void printStats(Print& out);
  rlmesh_device_robot_status_t status() const;

  // Latches an e-stop, from a button: every commanded part stops on its next
  // due(), before begin() too and with or without a host, and stays stopped
  // across a reboot.
  void estop(const char* reason = "e-stop button");
  // Clears it, whoever set it. Call it only from a local action on the board,
  // with the button released. The session needs a disarm and an arm after it.
  void clearEstop();
  // Whether an e-stop holds it: its own latch, or the session's until that is
  // disarmed.
  bool estopped() const;

  // Keeps every part on TCP (false) though the host offers UDP. Call it between
  // begin() and the first poll().
  void useDatagram(bool on);

  // For a hand-written map, by the part's index in it (or -1): one control tick
  // of its command group, a sample of it, and the end of a handover between two
  // members of a group (rlmesh_device.h).
  int part(const char* path) const;
  TickResult tick(int part, rlmesh_device_tick_t& out);
  int publish(int part, const void* value, size_t len);
  void handoverDone(int part);

 private:
  // Its own frame, for the build's stack check.
  __attribute__((noinline)) bool start(const char* address, const char* name, const char* robotJson,
                                       uint32_t heartbeatMs);
  void say(const char* what, const char* detail = "") const;
  void sayFault();
  // Keeps the e-stop latch in NVS, writing only when it changes.
  void persistLatch();

  detail::MapWriter map_;
  rlmesh_device_robot_t* robot_ = nullptr;
  rlmesh_zenoh_t* zenoh_ = nullptr;
  Print* log_ = nullptr;
  String name_;
  String fault_;
  bool joined_ = false;
  bool held_ = false;
  int8_t persisted_ = -1;
};

template <typename T>
std::optional<T> Part<T>::due() {
  uint64_t now = esp32::nowUs();
  if (now < nextUs_) return std::nullopt;
  nextUs_ += periodUs_;
  if (nextUs_ <= now) nextUs_ = now + periodUs_;
  rlmesh_device_tick_t tick;
  stopped_ = robot_->tick(index_, tick) != TickResult::Ready || !tick.has_action ||
             tick.value_len != sizeof(T);
  if (!stopped_) {
    memcpy(&value_, tick.value, sizeof value_);
  } else if (!holds_) {
    value_ = T{};
  }
  return value_;
}

template <typename T>
bool Part<T>::publish(const T& value) {
  return robot_->publish(index_, &value, sizeof value) == RLMESH_DEVICE_OK;
}

}  // namespace rlmesh

#endif
