#ifndef ESP_WIFI_H_
#define ESP_WIFI_H_

#include <cstdint>

enum wifi_ps_type_t { WIFI_PS_NONE, WIFI_PS_MIN_MODEM, WIFI_PS_MAX_MODEM };
enum { WIFI_SECOND_CHAN_NONE, WIFI_IF_STA };
struct wifi_ap_record_t {
  uint8_t primary;
  int second;
  int8_t rssi;
};
struct wifi_config_t {
  struct {
    uint16_t listen_interval;
  } sta;
};
#define ESP_OK 0
inline int esp_wifi_get_ps(wifi_ps_type_t*) { return -1; }
inline int esp_wifi_sta_get_ap_info(wifi_ap_record_t*) { return -1; }
inline int esp_wifi_get_config(int, wifi_config_t*) { return -1; }

#endif
