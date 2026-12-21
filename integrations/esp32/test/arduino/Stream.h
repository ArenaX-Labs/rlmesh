#ifndef STREAM_H_
#define STREAM_H_

#include <cstdint>

#include "Print.h"

typedef void* TaskHandle_t;
typedef uint32_t TickType_t;
#define portTICK_PERIOD_MS 1
#define pdTRUE 1
inline void xTaskNotifyGive(TaskHandle_t) {}
inline uint32_t ulTaskNotifyTake(int, TickType_t) { return 0; }
inline TaskHandle_t xTaskGetCurrentTaskHandle() { return nullptr; }

#endif
