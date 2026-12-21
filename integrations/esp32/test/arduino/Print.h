#ifndef PRINT_H_
#define PRINT_H_

#include <cstdarg>
#include <cstdio>
#include <string>

// Keeps what is printed.
class Print {
 public:
  void begin(unsigned long) {}
  void print(const char* text) { printed += text; }
  void println(const char* text = "") { printed += std::string(text) + "\n"; }
  void printf(const char* format, ...) __attribute__((format(printf, 2, 3))) {
    char line[256];
    va_list args;
    va_start(args, format);
    vsnprintf(line, sizeof line, format, args);
    va_end(args);
    printed += line;
  }

  std::string printed;
};

#endif
