#ifndef GIMBAL_MAP_H_
#define GIMBAL_MAP_H_

#include <RLMeshTether.h>

enum Part : uint8_t { SERVOS = 0 };
enum SafeBehaviour : uint8_t { SAFE_HOLD = 0 };
const SafeBehaviour SERVOS_SAFE = SAFE_HOLD;

struct ServosCmd {
  float pos[2];
};
struct ServosState {
  float pos[2];
};
static_assert(sizeof(ServosCmd) == 8, "ServosCmd is 8 dense bytes");
static_assert(sizeof(ServosState) == 8, "ServosState is 8 dense bytes");

struct GimbalMap {
  typedef ::Part Part;
  typedef ::SafeBehaviour SafeBehaviour;
  static const uint8_t kParts = 1;

  static const rlmesh::tether::BoardSpec& spec() {
    static const uint8_t map[] PROGMEM =
        "{\"servos\":{\"kind\":\"joints\",\"names\":[\"pan\",\"tilt\"],\"fields\":[\"pos\"],"
        "\"hz\":50,\"command\":\"position\",\"safe\":\"hold\","
        "\"limits\":{\"pos\":[[-0.6,0.6],[-0.4,0.4]]}}}";
    static const uint8_t boardId[8] PROGMEM = {0x3e, 0x91, 0x0c, 0x5a, 0xd2, 0x47, 0x88, 0x1f};
    static const uint8_t name[] PROGMEM = "gimbal-1";
    static const rlmesh::tether::PartSpec parts[kParts] = {{8, 8, SERVOS_SAFE}};
    static const rlmesh::tether::BoardSpec s = {
        rlmesh::tether::Bytes::progmem(map, sizeof map - 1),
        0xD597A400u,
        rlmesh::tether::Bytes::progmem(boardId, 8),
        rlmesh::tether::Bytes::progmem(name, sizeof name - 1),
        parts,
        kParts,
    };
    return s;
  }
};

#endif
