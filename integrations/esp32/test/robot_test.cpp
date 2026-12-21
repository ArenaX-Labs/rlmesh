// The sketch's Robot (src/robot.cpp) over a transport that never reaches a host.
#include <Preferences.h>

#include <cstdio>

#include "RLMesh.h"
#include "rlmesh_transport.h"

struct rlmesh_zenoh_t {
  int unused;
};

static bool links = true;

size_t rlmesh_zenoh_size() { return sizeof(rlmesh_zenoh_t); }
uint32_t rlmesh_zenoh_failures(rlmesh_zenoh_t*) { return 0; }
void rlmesh_zenoh_send_counts(rlmesh_zenoh_t*, uint32_t*, uint32_t*) {}
void rlmesh_zenoh_poll_gaps(rlmesh_zenoh_t*, uint32_t*, uint32_t*) {}
void rlmesh_zenoh_beacon_lock(rlmesh_zenoh_t*, float*, uint32_t*, float*, uint32_t*) {}
uint32_t rlmesh_zenoh_tasks() { return 0; }
int rlmesh_zenoh_open(rlmesh_zenoh_t*, rlmesh_device_robot_t*, rlmesh_device_now_us_fn) {
  return links ? 0 : -1;
}
int rlmesh_zenoh_poll(rlmesh_zenoh_t*) { return 0; }
void rlmesh_zenoh_on_input(rlmesh_zenoh_t*, void (*)(void*), void*) {}
void rlmesh_zenoh_close(rlmesh_zenoh_t*) {}

namespace rlmesh::esp32 {
uint64_t nowUs() {
  static uint64_t now = 0;
  return now += 1000;
}
int fillRandom(uint8_t*, size_t) { return -1; }
}  // namespace rlmesh::esp32

static int failed = 0;

#define EXPECT(what)                                                   \
  do {                                                                 \
    if (!(what)) {                                                     \
      fprintf(stderr, "robot_test.cpp:%d: not %s\n", __LINE__, #what); \
      failed = 1;                                                      \
    }                                                                  \
  } while (0)

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const char* address = argv[1];
  rlmesh::Robot robot;
  auto wheel = robot.add("wheel", rlmesh::Joints<1>{
                                      .names = {"axle"},
                                      .hz = 50,
                                      .command = rlmesh::Command::Velocity,
                                      .safe = rlmesh::Safe::Stop,
                                  });
  auto stops = [&] { return !wheel.due() && wheel.safe(); };

  EXPECT(robot.begin(address, "cart"));
  EXPECT(!stops());
  robot.estop();
  EXPECT(stops());
  robot.poll();
  EXPECT(Preferences::stored);
  robot.end();
  EXPECT(stops());
  EXPECT(!robot.running());
  Preferences::stored = false;
  EXPECT(robot.begin(address, "cart"));
  EXPECT(robot.estopLatched());
  EXPECT(stops());
  EXPECT(!robot.begin("not an address", "cart"));
  EXPECT(stops());
  links = false;
  EXPECT(!robot.begin(address, "cart"));
  EXPECT(stops());
  robot.clearEstop();
  EXPECT(!stops());
  EXPECT(!Preferences::stored);
  robot.estop();
  robot.poll();
  EXPECT(Preferences::stored);
  return failed;
}
