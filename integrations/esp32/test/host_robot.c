#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <time.h>

#include "rlmesh_device.h"
#include "rlmesh_zenoh.h"

static const char kMap[] =
    "{\"eyes\":{\"kind\":\"joints\",\"names\":[\"pan\",\"tilt\"],\"fields\":[\"pos\"],"
    "\"hz\":50,\"command\":\"position\",\"safe\":\"hold\","
    "\"limits\":{\"pos\":[[-0.6,0.6],[-0.4,0.4]]}}}";

static uint64_t now_us(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000u + (uint64_t)t.tv_nsec / 1000u;
}

static int fill_random(uint8_t* buf, size_t len) {
  while (len > 0) {
    ssize_t n = getrandom(buf, len, 0);
    if (n <= 0) return -1;
    buf += n;
    len -= (size_t)n;
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: host_robot <host:port#secret.hostkey> [seconds]\n");
    return 2;
  }
  int seconds = argc > 2 ? atoi(argv[2]) : 15;
  int udp = argc > 3 && strcmp(argv[3], "udp") == 0;
  rlmesh_device_robot_config_t config = {argv[1], "eyes", kMap, 50, fill_random};
  rlmesh_device_robot_t* robot = NULL;
  int rc = rlmesh_device_robot_new(&config, &robot);
  if (rc != RLMESH_DEVICE_OK) {
    fprintf(stderr, "rlmesh_device_robot_new: %d (not an address with its key?)\n", rc);
    return 1;
  }
  int eyes = rlmesh_device_robot_part(robot, "eyes");
  rlmesh_zenoh_t z;
  if (eyes < 0 || rlmesh_zenoh_open(&z, robot, now_us) != 0) {
    fprintf(stderr, "no transport\n");
    return 1;
  }
  uint16_t port = 0;
  const char* host = rlmesh_device_robot_host(robot, &port);
  printf("joining %s:%u\n", host, port);

  rlmesh_device_robot_status_t status;
  uint64_t start = now_us(), joined = 0, next_sample = 0;
  uint8_t phase = 255;
  unsigned published = 0, applied[2] = {0, 0};
  float position[2] = {0.1f, 0.2f};
  static const float targets[2][2] = {{0.25f, -0.1f}, {-0.2f, 0.15f}};
  int ok = 0;
  while (now_us() - start < (uint64_t)seconds * 1000000u) {
    rlmesh_zenoh_poll(&z);
    rlmesh_device_robot_status(robot, &status);
    if (status.phase != phase) {
      phase = status.phase;
      printf("%6.3f s  phase %u  fault %u (status %u)  generation %u\n",
             (double)(now_us() - start) / 1e6, phase, status.fault, status.refused_status,
             status.generation);
      if (phase == 4 && joined == 0) joined = now_us();
    }
    if (status.phase == 4 && now_us() >= next_sample) {
      rlmesh_device_tick_t tick;
      int result = rlmesh_device_robot_tick(robot, (uint8_t)eyes, now_us(), &tick);
      if (result == 1 && tick.has_action) {
        /* It holds the last target while a host without a CPU sends none. */
        bool drives = tick.mode == RLMESH_DEVICE_DRIVING;
        if ((!drives && tick.mode != RLMESH_DEVICE_HOLD) || tick.value_len != sizeof position) {
          fprintf(stderr, "invalid action: mode %u, %zu bytes\n", tick.mode, tick.value_len);
          break;
        }
        int target = memcmp(tick.value, targets[0], sizeof position) == 0   ? 0
                     : memcmp(tick.value, targets[1], sizeof position) == 0 ? 1
                                                                            : -1;
        if (target < 0) {
          fprintf(stderr, "unexpected command target\n");
          break;
        }
        memcpy(position, tick.value, sizeof position);
        applied[target] += drives;
      }
      next_sample = now_us() + 20000;
      uint64_t t = now_us();
      if (rlmesh_device_robot_publish(robot, (uint8_t)eyes, t, (const uint8_t*)position,
                                      sizeof position, t) == RLMESH_DEVICE_OK) {
        published++;
      }
    }
    if (status.phase == 4 && status.echoes >= 20 && published >= 5 && applied[0] >= 1 &&
        applied[1] >= 20) {
      ok = 1;
      break;
    }
    struct timespec pause = {0, 1000000};
    nanosleep(&pause, NULL);
  }
  printf("joined in %.3f s, %llu echoes, %u samples, mode %u, epoch %llu, %u transport failures\n",
         joined ? (double)(joined - start) / 1e6 : -1.0, (unsigned long long)status.echoes,
         published, status.mode, (unsigned long long)status.epoch, z.failed);
  printf("applied targets: %u, %u ticks\n", applied[0], applied[1]);
  rlmesh_device_datagram_stats_t dgram;
  if (rlmesh_device_robot_datagram_stats(robot, &dgram) == RLMESH_DEVICE_OK) {
    rlmesh_zenoh_stats_t stats;
    rlmesh_zenoh_stats(&z, &stats);
    printf(
        "datagram path: active %u, sent %llu, received %llu, lost %llu, unopened %llu, "
        "fallbacks %lu; socket sent %lu, unsent %lu, received %lu, dropped %lu\n",
        dgram.active, (unsigned long long)dgram.sent, (unsigned long long)dgram.received,
        (unsigned long long)dgram.lost, (unsigned long long)dgram.unopened,
        (unsigned long)dgram.fallbacks, (unsigned long)stats.dgram_sent,
        (unsigned long)stats.dgram_unsent, (unsigned long)stats.dgram_received,
        (unsigned long)stats.dgram_dropped);
    if (udp && (!dgram.active || dgram.received == 0)) ok = 0;
  } else if (udp) {
    printf("the datagram path was not offered\n");
    ok = 0;
  }
  if (z.failed != 0) ok = 0;
  rlmesh_zenoh_close(&z);
  rlmesh_device_robot_free(robot);
  printf(ok ? "ok\n" : "FAIL\n");
  return ok ? 0 : 1;
}
