#ifndef RLMESH_ZENOH_H_
#define RLMESH_ZENOH_H_

#include <stdbool.h>
#include <stdint.h>
#include <zenoh-pico.h>

#include "rlmesh_device.h"
#include "rlmesh_txq.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The view, the heartbeat echo, the keys, the e-stops, and one for each commanded part. */
#define RLMESH_ZENOH_SUBS 16
#define RLMESH_ZENOH_TOKENS 2
/* Samples arrive unverified, so they queue for the robot only up to this. */
#define RLMESH_ZENOH_QUEUE_BYTES (6 * 1024)
/* Milliseconds. A read blocks zenoh-pico's one task per session: keep-alives, lease checks,
 * query timeouts and closing the session all wait behind it. */
#define RLMESH_ZENOH_RECV_TIMEOUT_MS "1000"

/* test/check_stack.py holds the deepest call, opening a session, to this stack. The priority is
 * that of zenoh-pico's read tasks. */
#define RLMESH_ZENOH_TX_STACK (8 * 1024)
#define RLMESH_ZENOH_TX_PRIORITY 12
/* What the network task is sending counts for at most half of it, so a stalled send never crowds
 * out the newest state. Past it the oldest sample goes, then the oldest heartbeat. */
#define RLMESH_ZENOH_TX_BYTES (4 * 1024)

/* The UDP socket has a task of its own, so neither a name lookup nor a read holds up the loop. */
#define RLMESH_ZENOH_RX_STACK (5 * 1024)
#define RLMESH_ZENOH_RX_PRIORITY 12
#define RLMESH_ZENOH_DGRAM_POLL_MS 100
#define RLMESH_ZENOH_DATAGRAM_CLASS RLMESH_DEVICE_CLASSES
/* Refused in a row; one that would only block does not count. */
#define RLMESH_ZENOH_DGRAM_FAILURES 3

struct rlmesh_zenoh_event;
struct rlmesh_zenoh_op;
struct rlmesh_zenoh_t;

typedef struct rlmesh_zenoh_stats_t {
  /* tx_dropped counts the samples a newer one replaced too. */
  uint32_t tx_dropped;
  uint32_t tx_replaced;
  uint32_t failed;
  uint32_t dgram_sent;
  uint32_t dgram_unsent;
  uint32_t dgram_received;
  uint32_t dgram_dropped;
  /* A newer one of their route waited already, or came before the loop took them. */
  uint32_t dgram_superseded;
  uint32_t superseded;
} rlmesh_zenoh_stats_t;

typedef struct rlmesh_zenoh_sub_t {
  struct rlmesh_zenoh_t* z;
  uint8_t sub;
  /* The slot is free for the next subscription. */
  bool dropped;
} rlmesh_zenoh_sub_t;

typedef struct rlmesh_zenoh_t {
  z_owned_session_t sessions[RLMESH_DEVICE_CLASSES];
  bool open[RLMESH_DEVICE_CLASSES];
  /* Not tried again before the robot's next reset, so that its retries pace the attempts: each
   * can block for seconds. */
  bool unreachable[RLMESH_DEVICE_CLASSES];
  /* The host the open sessions reach: a reset to another closes them. */
  char host[64];
  uint16_t port;
  z_owned_subscriber_t subs[RLMESH_ZENOH_SUBS];
  rlmesh_zenoh_sub_t sub_ctx[RLMESH_ZENOH_SUBS];
  uint8_t sub_count;
  z_owned_liveliness_token_t tokens[RLMESH_ZENOH_TOKENS];
  uint8_t token_count;
  z_owned_mutex_t lock;
  struct rlmesh_zenoh_event* head;
  struct rlmesh_zenoh_event* tail;
  size_t queued;
  rlmesh_device_robot_t* robot;
  rlmesh_device_now_us_fn now_us;
  uint32_t failed;
  bool stopping;
  rlmesh_zenoh_stats_t stats;
  /* The polling thread's own. */
  uint64_t polled_us;
  uint64_t poll_gap_max_us;
  uint32_t poll_gaps_long;
  /* Called under `lock`. */
  void (*wake)(void*);
  void* wake_arg;
  /* What waits for the network task, under `lock`: actions in order, then publications. */
  z_owned_task_t tx_task;
  z_owned_condvar_t tx_wake;
  struct rlmesh_zenoh_op* ops;
  struct rlmesh_zenoh_op* ops_tail;
  rlmesh_txq_t txq;
  char target_host[64];
  uint16_t target_port;
  /* Under `lock`. `dgram_want` numbers the loop's requests to open; 0 is closed. */
  z_owned_task_t rx_task;
  uint32_t dgram_want;
  char dgram_host[64];
  uint16_t dgram_port;
  bool dgram_failed;
  uint8_t dgram_refused;
  int dgram_fd;
  z_owned_mutex_t dgram_lock;
  bool rx_started;
  /* The task has returned, and is joined at the next poll. */
  bool rx_ended;
  uint8_t* dgram_buf;
} rlmesh_zenoh_t;

/* Prepares the transport for `robot`, which stays the caller's: sessions open
 * to the robot's host (rlmesh_device_robot_host) as its actions need them. */
int rlmesh_zenoh_open(rlmesh_zenoh_t* z, rlmesh_device_robot_t* robot,
                      rlmesh_device_now_us_fn now_us);

int rlmesh_zenoh_poll(rlmesh_zenoh_t* z);

/* `wake` runs on whichever task queued the input, and at once if something already waits. */
void rlmesh_zenoh_on_input(rlmesh_zenoh_t* z, void (*wake)(void*), void* arg);

void rlmesh_zenoh_stats(rlmesh_zenoh_t* z, rlmesh_zenoh_stats_t* out);

void rlmesh_zenoh_send_counts(rlmesh_zenoh_t* z, uint32_t* replaced, uint32_t* dropped);

/* Since the last call, which clears them: from the loop's thread only. */
void rlmesh_zenoh_poll_gaps(rlmesh_zenoh_t* z, uint32_t* longest_us, uint32_t* over_50ms);

/* For the firmware's stack check. */
size_t rlmesh_zenoh_tx_stack(void);
size_t rlmesh_zenoh_rx_stack(void);

void rlmesh_zenoh_close(rlmesh_zenoh_t* z);

#ifdef __cplusplus
}
#endif

#endif
