// A robot's parts, described as values:
//
//   auto servos = robot.add("servos", rlmesh::Joints<2>{
//                                         .names = {"pan", "tilt"},
//                                         .hz = 50,
//                                         .command = rlmesh::Command::Position,
//                                         .safe = rlmesh::Safe::Hold,
//                                         .limits = {{-0.6, 0.6}, {-0.4, 0.4}},
//                                     });
//
// add() returns the part's handle: due() is its command for this control
// tick, publish() its sample.

#ifndef RLMESH_MAP_H_
#define RLMESH_MAP_H_

#include <WString.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <type_traits>

namespace rlmesh {

class Robot;

// How a part is commanded; None publishes only.
enum class Command { None, Position, Velocity, Torque };

// What a part does when nothing drives it: keep its last target, or stop. A
// commanded part names one.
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
  std::optional<Safe> safe;
};

// N joints by name. It publishes each joint's position; a commanded set
// takes one target per joint.
template <size_t N>
struct Joints {
  using Value = std::array<float, N>;
  std::array<const char*, N> names;
  float hz;
  Command command = Command::None;
  std::optional<Safe> safe;
  // Every joint's range or none, for a commanded set, in the command's
  // quantity (position, velocity or torque): enforced on the board whatever a
  // policy sends.
  Range limits[N] = {};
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
// std::array<float, N>. Naming a `command` makes it commandable.
template <typename T>
struct Custom {
  static_assert(detail::IsFloats<T>::value, "Custom<T> takes a float or a std::array<float, N>");
  using Value = T;
  const char* kind;
  const char* field;
  float hz;
  const char* command = nullptr;
  std::optional<Safe> safe;
};

namespace detail {

// The map as the host reads it, written part by part. A part it can't write
// (a missing name, safe behaviour or limit) leaves it invalid.
class MapWriter {
 public:
  void open(const char* path, const char* kind) {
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
    if (!std::isfinite(value)) fail();
    json_ += String(value, 4);
  }
  void quote(const char* text_) {
    if (text_ == nullptr) return fail();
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
    text("command", kModes[static_cast<int>(command)]);
    if (!safe) return fail();
    text("safe", *safe == Safe::Hold ? "hold" : "stop");
  }
  void fail() { ok_ = false; }
  bool ok() const { return ok_; }
  int parts() const { return parts_; }
  const String& written() const { return json_; }
  String json() const { return parts_ == 0 ? String("{}") : json_ + "}}"; }

 private:
  String json_;
  int parts_ = 0;
  bool ok_ = true;
};

inline void write(MapWriter& out, const char* path, const Gripper& part) {
  out.open(path, "gripper");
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
  if (limited && (!every || part.command == Command::None)) out.fail();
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
  if (!field.ok()) out.fail();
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
    if (!part.safe) return out.fail();
    out.text("safe", *part.safe == Safe::Hold ? "hold" : "stop");
  }
}

}  // namespace detail

// One part of a robot: what Robot::add returns.
template <typename T>
class Part {
 public:
  // One control tick, at the part's rate, whether or not the robot runs: the
  // command to apply now, if there is one. With none, check safe(): a motor
  // keeps its last command until the sketch gives it another.
  std::optional<T> due();
  // Whether the last due() asked for the part's safe behaviour: the session is
  // disarmed or e-stopped, nothing has driven the part for too long, or the
  // host is lost.
  bool safe() const { return safe_; }
  // Publishes the part's state, captured now. False before the robot runs.
  bool publish(const T& value);

 private:
  friend class Robot;
  Part(Robot& robot, int index) : robot_(&robot), index_(index) {}
  Robot* robot_;
  int index_;
  bool safe_ = false;
};

}  // namespace rlmesh

#endif  // RLMESH_MAP_H_
