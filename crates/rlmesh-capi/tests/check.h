#pragma once
#include <rlmesh.h>
#include <stdatomic.h>
#include <stdio.h>

static atomic_int failures;

#define CHECK(x)                                                                       \
  do {                                                                                 \
    if (!(x)) {                                                                        \
      const char* error = rlmesh_last_error_message();                                 \
      fprintf(stderr, "%s:%d: %s (%s)\n", __FILE__, __LINE__, #x, error ? error : ""); \
      ++failures;                                                                      \
    }                                                                                  \
  } while (0)
