#pragma once
#include <utility>

// A C++17 stand-in for designated initializers.
template <class Options, class Set>
Options with(Set&& set) {
  Options options;
  std::forward<Set>(set)(options);
  return options;
}
