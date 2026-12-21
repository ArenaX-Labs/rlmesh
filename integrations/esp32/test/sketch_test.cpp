// The example sketches as a board runs them (SKETCH is one's path), with no host.
#include <Preferences.h>

#include "fake_board.h"
#include SKETCH

int main() {
  setup();
  EXPECT(RESTING != 0 || written_before_wifi == 4);  // Wheels stop before setup waits.
  for (int i = 0; i < 100; ++i) {
    clock_us += 5000;
    loop();
  }
  EXPECT(!pins.empty());
  for (auto [pin, duty] : pins) EXPECT(duty == RESTING);
  return failed;
}
