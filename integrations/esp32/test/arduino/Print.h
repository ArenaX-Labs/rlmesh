#ifndef PRINT_H_
#define PRINT_H_

class Print {
 public:
  void print(const char*) {}
  void println(const char* = "") {}
  void printf(const char*, ...) __attribute__((format(printf, 2, 3))) {}
};

#endif
