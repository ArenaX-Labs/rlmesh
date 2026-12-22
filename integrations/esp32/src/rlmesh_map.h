// A robot's parts, described as values (RLMesh.h).

#ifndef RLMESH_MAP_H_
#define RLMESH_MAP_H_

#include <WString.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <optional>
#include <type_traits>

namespace rlmesh {

class Robot;

// How a part is commanded; None publishes only.
enum class Command { None, Position, Velocity, Torque };

// What a part does when nothing drives it: keep its last target, or stop.
enum class Safe { Hold, Stop };

// A lower and an upper bound.
struct Range {
  float lo = 0;
  float hi = 0;
};

// One value from 0 (closed, off) to 1 (open, on), commanded by position.
struct Gripper {
  using Value = float;
  float hz;
  Safe safe = Safe::Hold;
  // Where it goes before its first command, 0 to 1.
  float start = 0;
};

// N joints by name, in radians. It publishes each joint's position; a commanded
// set takes one target per joint.
template <size_t N>
struct Joints {
  using Value = std::array<float, N>;
  std::array<const char*, N> names;
  float hz;
  Command command = Command::None;
  // By default a position holds and a velocity or torque stops, which is all
  // those two can do.
  std::optional<Safe> safe = {};
  // Every joint's range or none, in the command's quantity: enforced on the
  // board whatever a policy sends.
  Range limits[N] = {};
  // Where a position goes before its first command, within its limits.
  Value start = {};
};

namespace detail {
template <typename T>
struct IsFloats : std::false_type {};
template <>
struct IsFloats<float> : std::true_type {};
template <size_t N>
struct IsFloats<std::array<float, N>> : std::true_type {};
}  // namespace detail

// A part of your own kind ("light/led"): one field of `T`, a float or a
// std::array<float, N>. Naming a `command` makes it commandable, and then it
// names its safe behaviour too.
template <typename T>
struct Custom {
  static_assert(detail::IsFloats<T>::value, "Custom<T> takes a float or a std::array<float, N>");
  using Value = T;
  const char* kind;
  const char* field;
  float hz;
  const char* command = nullptr;
  std::optional<Safe> safe = {};
  T start = {};
};

namespace detail {

// The map as the host reads it, written part by part. A part it can't write
// (a missing name, safe behaviour or limit) leaves it invalid.
class MapWriter {
 public:
  void open(const char* path, const char* kind) {
    path_ = path != nullptr ? path : "?";
    json_ += parts_++ == 0 ? "{" : "},";
    quote(path);
    json_ += ":{\"kind\":";
    quote(kind);
  }
  void key(const char* name) {
    json_ += ',';
    quote(name);
    json_ += ':';
  }
  void number(const char* name, float value) {
    key(name);
    raw(value);
  }
  void text(const char* name, const char* value) {
    key(name);
    quote(value);
  }
  void raw(const char* text_) { json_ += text_; }
  void raw(float value) {
    if (!std::isfinite(value)) fail("a number is not finite");
    json_ += String(value, 4);
  }
  void quote(const char* text_) {
    if (text_ == nullptr) return fail("a name is missing");
    json_ += '"';
    for (const char* c = text_; *c != '\0'; ++c) {
      if (*c == '"' || *c == '\\') json_ += '\\';
      json_ += *c;
    }
    json_ += '"';
  }
  void commanded(Command command, std::optional<Safe> safe) {
    static const char* const kModes[] = {"", "position", "velocity", "torque"};
    if (command == Command::None) return;
    bool holds = command == Command::Position;
    if (!holds && safe == Safe::Hold) fail("a velocity or torque can only stop, not hold");
    text("command", kModes[static_cast<int>(command)]);
    text("safe", safe.value_or(holds ? Safe::Hold : Safe::Stop) == Safe::Hold ? "hold" : "stop");
  }
  // Keeps the first reason, after the part's path.
  void fail(const char* why) {
    if (!ok()) return;
    error_ = path_;
    error_ += ": ";
    error_ += why;
  }
  bool ok() const { return error_.length() == 0; }
  const char* error() const { return error_.c_str(); }
  int parts() const { return parts_; }
  const String& written() const { return json_; }
  String json() const { return parts_ == 0 ? String("{}") : json_ + "}}"; }

 private:
  String json_;
  String path_;
  String error_;
  int parts_ = 0;
};

// Whether a part keeps its last value while nothing drives it.
inline bool holds(const Gripper&) { return true; }
template <size_t N>
bool holds(const Joints<N>& part) {
  return part.command == Command::Position;
}
template <typename T>
bool holds(const Custom<T>& part) {
  return part.safe == Safe::Hold;
}

// What a part is due before its first command: `start`, within its limits.
template <typename P>
typename P::Value first(const P& part) {
  return part.start;
}
template <size_t N>
std::array<float, N> first(const Joints<N>& part) {
  std::array<float, N> value = part.start;
  for (size_t i = 0; i < N; ++i) {
    const Range& range = part.limits[i];
    if (range.lo < range.hi) value[i] = std::fmin(std::fmax(value[i], range.lo), range.hi);
  }
  return value;
}

inline float first(const Gripper& part) { return std::fmin(std::fmax(part.start, 0.0f), 1.0f); }

inline void write(MapWriter& out, const char* path, const Gripper& part) {
  out.open(path, "gripper");
  if (first(part) != part.start) out.fail("start is outside 0 to 1");
  out.number("hz", part.hz);
  out.commanded(Command::Position, part.safe);
}

template <size_t N>
void write(MapWriter& out, const char* path, const Joints<N>& part) {
  out.open(path, "joints");
  out.key("names");
  out.raw("[");
  for (size_t i = 0; i < N; ++i) {
    if (i != 0) out.raw(",");
    out.quote(part.names[i]);
  }
  out.raw("],\"fields\":[\"pos\"]");
  out.number("hz", part.hz);
  out.commanded(part.command, part.safe);
  bool limited = false;
  bool every = true;
  for (const Range& range : part.limits) {
    limited = limited || range.lo != range.hi;
    every = every && range.lo < range.hi;
  }
  if (limited && !every) out.fail("limits cover every joint, lower bound first, or none");
  if (limited && part.command == Command::None) out.fail("limits are for a commanded part");
  if (first(part) != part.start && holds(part)) out.fail("start is outside its limits");
  if (limited && part.command != Command::None) {
    const char* const kFields[] = {"", "pos", "vel", "effort"};
    out.key("limits");
    out.raw("{");
    out.quote(kFields[static_cast<int>(part.command)]);
    out.raw(":[");
    for (size_t i = 0; i < N; ++i) {
      if (i != 0) out.raw(",");
      out.raw("[");
      out.raw(part.limits[i].lo);
      out.raw(",");
      out.raw(part.limits[i].hi);
      out.raw("]");
    }
    out.raw("]}");
  }
}

template <typename T>
void write(MapWriter& out, const char* path, const Custom<T>& part) {
  String schema = "{";
  out.open(path, part.kind);
  out.number("hz", part.hz);
  MapWriter field;
  field.quote(part.field);
  if (!field.ok()) out.fail("a name is missing");
  schema += field.written();
  schema += ":[\"float32\",[";
  schema += String(static_cast<unsigned>(sizeof(T) / sizeof(float)));
  schema += "]]}";
  out.key("fields");
  out.raw(schema.c_str());
  if (part.command != nullptr) {
    out.text("command", part.command);
    out.key("command_fields");
    out.raw(schema.c_str());
    if (!part.safe) return out.fail("a commanded part names its safe behaviour");
    bool turns = strcmp(part.command, "velocity") == 0 || strcmp(part.command, "torque") == 0;
    if (turns && part.safe == Safe::Hold) out.fail("a velocity or torque can only stop, not hold");
    out.text("safe", *part.safe == Safe::Hold ? "hold" : "stop");
  }
}

}  // namespace detail

}  // namespace rlmesh

#endif  // RLMESH_MAP_H_
