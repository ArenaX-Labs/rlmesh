#ifndef PREFERENCES_H_
#define PREFERENCES_H_

class Preferences {
 public:
  bool begin(const char*, bool) { return true; }
  void end() {}
  bool getBool(const char*, bool) { return stored; }
  void putBool(const char*, bool value) { stored = value; }

  static inline bool stored = false;
};

#endif
