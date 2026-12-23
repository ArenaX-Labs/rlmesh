#ifndef WIFI_H_
#define WIFI_H_

#include <cmath>
#include <cstdint>
#include <map>

#include "Print.h"

#define WIFI_STA 1
#define WL_CONNECTED 3
#define HALF_PI 1.5707963267948966

inline std::map<int, uint32_t> pins;
inline size_t written_before_wifi = 0;

struct {
  void mode(int) {}
  void setSleep(bool) {}
  void begin(const char*, const char*) {}
  int status() {
    written_before_wifi = pins.size();
    return WL_CONNECTED;
  }
} WiFi;

inline Print Serial;
inline void ledcAttach(int, int, int) {}
inline void ledcWrite(int pin, uint32_t duty) { pins[pin] = duty; }
inline void analogWrite(int pin, int duty) { pins[pin] = uint32_t(duty); }
inline void delay(unsigned) {}
inline void enableLoopWDT() {}

#endif
