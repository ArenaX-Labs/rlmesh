// A transport that never reaches a host, and a clock the test moves.
#ifndef FAKE_BOARD_H_
#define FAKE_BOARD_H_

#include "RLMesh.h"
#include "rlmesh_transport.h"

struct rlmesh_zenoh_t {
  int unused;
};

inline bool links = true;
inline uint64_t clock_us = 1000000;

extern "C" {
size_t rlmesh_zenoh_size() { return sizeof(rlmesh_zenoh_t); }
uint32_t rlmesh_zenoh_failures(rlmesh_zenoh_t*) { return 0; }
void rlmesh_zenoh_send_counts(rlmesh_zenoh_t*, uint32_t* replaced, uint32_t* dropped) {
  *replaced = *dropped = 0;
}
void rlmesh_zenoh_poll_gaps(rlmesh_zenoh_t*, uint32_t* longest, uint32_t* held) {
  *longest = *held = 0;
}
int rlmesh_zenoh_open(rlmesh_zenoh_t*, rlmesh_device_robot_t*, rlmesh_device_now_us_fn) {
  return links ? 0 : -1;
}
int rlmesh_zenoh_poll(rlmesh_zenoh_t*) { return 0; }
void rlmesh_zenoh_on_input(rlmesh_zenoh_t*, void (*)(void*), void*) {}
void rlmesh_zenoh_close(rlmesh_zenoh_t*) {}
}

namespace rlmesh::esp32 {
uint64_t nowUs() { return clock_us; }
int fillRandom(uint8_t*, size_t) { return -1; }
}  // namespace rlmesh::esp32

inline int failed = 0;

#define EXPECT(what)                                                 \
  do {                                                               \
    if (!(what)) {                                                   \
      fprintf(stderr, "%s:%d: not %s\n", __FILE__, __LINE__, #what); \
      failed = 1;                                                    \
    }                                                                \
  } while (0)

#endif
