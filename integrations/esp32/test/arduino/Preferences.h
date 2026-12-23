#ifndef PREFERENCES_H_
#define PREFERENCES_H_

#include <cstdint>

// Arduino.h comes with the real one, and FreeRTOS with that.
typedef void* TaskHandle_t;
typedef uint32_t TickType_t;
#define portTICK_PERIOD_MS 1
#define pdTRUE 1
inline void xTaskNotifyGive(TaskHandle_t) {}
inline uint32_t ulTaskNotifyTake(int, TickType_t) { return 0; }
inline TaskHandle_t xTaskGetCurrentTaskHandle() { return nullptr; }

class Preferences {
 public:
  bool begin(const char*, bool) { return true; }
  void end() {}
  bool getBool(const char*, bool) { return stored; }
  void putBool(const char*, bool value) { stored = value; }

  static inline bool stored = false;
};

#endif
