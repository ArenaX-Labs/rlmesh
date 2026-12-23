#include <Preferences.h>
#include <stdio.h>
#include <stdlib.h>

#include "RLMesh.h"
#include "rlmesh_transport.h"

namespace rlmesh {

namespace {
const uint32_t kMaxWaitUs = 5000;

void wakeLoop(void* task) { xTaskNotifyGive(static_cast<TaskHandle_t>(task)); }

const char* const kLatchSpace = "rlmesh-estop";
const char* const kLatchKey = "latched";

bool storedLatch() {
  Preferences nvs;
  if (!nvs.begin(kLatchSpace, true)) return false;
  bool latched = nvs.getBool(kLatchKey, false);
  nvs.end();
  return latched;
}

void storeLatch(bool latched) {
  Preferences nvs;
  if (!nvs.begin(kLatchSpace, false)) return;
  nvs.putBool(kLatchKey, latched);
  nvs.end();
}

typedef unsigned long long ull;
}  // namespace

Robot::~Robot() {
  end();
  rlmesh_device_robot_free(robot_);
}

bool Robot::begin(const char* address, const char* name, uint32_t heartbeatMs) {
  if (!map_.ok()) {
    say("not started: ", map_.error());
    return false;
  }
  return start(address, name, map_.json().c_str(), heartbeatMs);
}

bool Robot::begin(const char* address, const char* name, const char* robotJson,
                  uint32_t heartbeatMs) {
  return start(address, name, robotJson, heartbeatMs);
}

bool Robot::start(const char* address, const char* name, const char* robotJson,
                  uint32_t heartbeatMs) {
  end();
  rlmesh_device_robot_config_t config = {address, name, robotJson, heartbeatMs, &esp32::fillRandom};
  rlmesh_device_robot_t* next = nullptr;
  if (rlmesh_device_robot_new(&config, &next) != RLMESH_DEVICE_OK) {
    char why[160];
    rlmesh_device_config_error(&config, why, sizeof why);
    say("not started: ", why);
    return false;
  }
  if (robot_ != nullptr) rlmesh_device_robot_follow(next, robot_);
  rlmesh_device_robot_free(robot_);
  robot_ = next;
  name_ = name;
  if (persisted_ == 1 || storedLatch()) {
    rlmesh_device_robot_estop(robot_, "latched before it started", esp32::nowUs());
    persisted_ = 1;
    say("still e-stopped from before it started");
  }
  zenoh_ = static_cast<rlmesh_zenoh_t*>(malloc(rlmesh_zenoh_size()));
  if (zenoh_ == nullptr || rlmesh_zenoh_open(zenoh_, robot_, &esp32::nowUs) != 0) {
    free(zenoh_);
    zenoh_ = nullptr;
    say("not started: no memory for the network");
    return false;
  }
  rlmesh_zenoh_on_input(zenoh_, &wakeLoop, xTaskGetCurrentTaskHandle());
  return true;
}

void Robot::poll() {
  if (robot_ == nullptr) return;
  // First, so that a stop poll() takes in reaches due() before a flash write.
  persistLatch();
  if (zenoh_ != nullptr) rlmesh_zenoh_poll(zenoh_);
  sayFault();
  if (zenoh_ == nullptr) return;
  uint64_t due = rlmesh_device_robot_next_due(robot_, esp32::nowUs());
  TickType_t ticks =
      TickType_t((due < kMaxWaitUs ? due : kMaxWaitUs) / (1000 * portTICK_PERIOD_MS));
  if (ticks > 0) ulTaskNotifyTake(pdTRUE, ticks);
}

void Robot::end() {
  if (zenoh_ != nullptr) {
    rlmesh_zenoh_close(zenoh_);
    free(zenoh_);
    zenoh_ = nullptr;
  }
  if (robot_ != nullptr) rlmesh_device_robot_leave(robot_);
  joined_ = false;
  fault_ = "";
}

void Robot::say(const char* what, const char* detail) const {
  if (log_ == nullptr) return;
  log_->print("RLMesh: ");
  log_->print(what);
  log_->println(detail);
}

void Robot::sayFault() {
  if (log_ == nullptr) return;
  bool now = joined();
  if (now && !joined_) {
    fault_ = "";
    say("joined as ", name_.c_str());
  }
  joined_ = now;
  rlmesh_device_robot_status_t s = status();
  bool held = s.mode == 5;
  if (held && !held_ && s.estop == 0)
    say("the session is e-stopped: clear it, then disarm and arm");
  held_ = held;
  if (now) return;
  char why[160];
  rlmesh_device_robot_fault(robot_, why, sizeof why);
  if (why[0] == '\0' || strcmp(why, fault_.c_str()) == 0) return;
  fault_ = why;
  say(why, "; trying again");
}

void Robot::persistLatch() {
  int8_t latched = status().estop != 0 ? 1 : 0;
  if (latched == persisted_) return;
  if (latched == 1) {
    say("e-stopped");
  } else if (persisted_ == 1) {
    say("e-stop cleared: disarm and arm the session to drive again");
  }
  storeLatch(latched == 1);
  persisted_ = latched;
}

rlmesh_device_robot_status_t Robot::status() const {
  rlmesh_device_robot_status_t s = {};
  if (robot_ != nullptr) rlmesh_device_robot_status(robot_, &s);
  return s;
}

bool Robot::estopped() const {
  if (robot_ == nullptr) return persisted_ == 1;
  rlmesh_device_robot_status_t s = status();
  return s.estop != 0 || s.mode == 5;
}

void Robot::estop(const char* reason) {
  if (robot_ != nullptr) {
    rlmesh_device_robot_estop(robot_, reason, esp32::nowUs());
  } else if (persisted_ != 1) {
    // begin() takes it from there.
    say("e-stopped");
    storeLatch(true);
    persisted_ = 1;
  }
}

void Robot::clearEstop() {
  if (robot_ != nullptr) {
    rlmesh_device_robot_clear_estop(robot_);
    persistLatch();
  } else {
    storeLatch(false);
    persisted_ = 0;
  }
}

void Robot::useDatagram(bool on) {
  if (robot_ != nullptr) rlmesh_device_robot_use_datagram(robot_, on ? 1 : 0);
}

int Robot::part(const char* path) const {
  return robot_ != nullptr ? rlmesh_device_robot_part(robot_, path) : -1;
}

TickResult Robot::tick(int part, rlmesh_device_tick_t& out) {
  if (robot_ == nullptr || part < 0 || part >= RLMESH_DEVICE_NO_PART)
    return TickResult::InvalidArgument;
  return static_cast<TickResult>(
      rlmesh_device_robot_tick(robot_, uint8_t(part), esp32::nowUs(), &out));
}

int Robot::publish(int part, const void* value, size_t len) {
  if (robot_ == nullptr || part < 0 || part >= RLMESH_DEVICE_NO_PART) return RLMESH_DEVICE_ERR_ARG;
  uint64_t now = esp32::nowUs();
  return rlmesh_device_robot_publish(robot_, uint8_t(part), now, static_cast<const uint8_t*>(value),
                                     len, now);
}

void Robot::handoverDone(int part) {
  if (robot_ != nullptr && part >= 0 && part < RLMESH_DEVICE_NO_PART) {
    rlmesh_device_robot_handover_done(robot_, uint8_t(part));
  }
}

void Robot::printStats(Print& out) {
  if (robot_ == nullptr) return;
  rlmesh_device_robot_status_t s = status();
  uint32_t longest = 0, held = 0, replaced = 0, crowded = 0, failed = 0;
  if (zenoh_ != nullptr) {
    rlmesh_zenoh_poll_gaps(zenoh_, &longest, &held);
    rlmesh_zenoh_send_counts(zenoh_, &replaced, &crowded);
    failed = rlmesh_zenoh_failures(zenoh_);
  }
  out.printf("robot: %s, joined %lu times, mode %u, %llu commands, %llu heartbeats answered\n",
             joined() ? "joined" : "away", (unsigned long)rlmesh_device_robot_attaches(robot_),
             s.mode, (ull)s.chunks_accepted, (ull)s.echoes);
  out.printf("loop: longest between polls %.1f ms, %lu over 50 ms\n", longest / 1000.0,
             (unsigned long)held);
  out.printf("send queue: replaced %lu, dropped %lu, failed %lu, no memory %llu\n",
             (unsigned long)replaced, (unsigned long)crowded, (unsigned long)failed,
             (ull)rlmesh_device_robot_unsent(robot_));

  out.print("refused:");
  for (uint8_t code = 1; code <= RLMESH_DEVICE_REFUSALS; ++code) {
    uint64_t n = rlmesh_device_robot_refusals_total(robot_, code);
    if (n != 0) out.printf(" %s %llu", rlmesh_device_refusal_name(code), (ull)n);
  }
  static const char* const kWhat[] = {"view", "reply", "command", "other"};
  out.print("; dropped:");
  for (uint8_t what = 0; what < 4; ++what) {
    for (uint8_t code = 1; code <= RLMESH_DEVICE_DROPPED; ++code) {
      uint64_t n = rlmesh_device_robot_dropped(robot_, what, code);
      if (n != 0) out.printf(" %s %s %llu", kWhat[what], rlmesh_device_dropped_name(code), (ull)n);
    }
  }
  out.println();

  rlmesh_device_publishing_t p;
  for (uint8_t part = 0; rlmesh_device_robot_publishing(robot_, part, &p) == RLMESH_DEVICE_OK;
       ++part) {
    out.printf("part %u: published %llu of %llu", part, (ull)p.state_sent, (ull)p.state_offered);
    rlmesh_device_chunk_timing_t t;
    if (rlmesh_device_robot_chunk_timing(robot_, part, &t) == RLMESH_DEVICE_OK) {
      out.printf(", took %llu of %llu chunks, lost %lu, late %.1f ms and %.1f ms apart at most",
                 (ull)t.accepted, (ull)t.received, (unsigned long)t.lost, t.late_max_us / 1000.0,
                 t.gap_max_us / 1000.0);
    }
    out.println();
  }

  rlmesh_device_datagram_stats_t d;
  if (rlmesh_device_robot_datagram_stats(robot_, &d) != RLMESH_DEVICE_OK) {
    out.println("path: tcp");
    return;
  }
  out.printf(
      "path: %s, sent %llu, received %llu, lost %llu, reordered %llu, unopened %llu, "
      "to tcp %lu times and back %lu\n",
      d.active ? "udp" : "tcp", (ull)d.sent, (ull)d.received, (ull)d.lost, (ull)d.reordered,
      (ull)d.unopened, (unsigned long)d.fallbacks, (unsigned long)d.returns);
}

}  // namespace rlmesh
