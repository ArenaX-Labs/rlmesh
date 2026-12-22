// Calls that must not compile (`mise run typecheck:javascript`), and the codes that a host's refusals become.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { type ErrorCode, errorCode } from "../src/error.js";
import { connectRobot, defineRobot } from "../src/node.js";

test("the host's refusals that a program can act on are codes, and the others are FAILED", () => {
  const proto = readFileSync(
    "../crates/rlmesh-protocol/proto/rlmesh/session/v2/session.proto",
    "utf8",
  );
  const refusals = [...proto.matchAll(/^\s*CTL_STATUS_([A-Z_]+) = \d+;/gm)].map((m) => m[1]!);
  const kept: ErrorCode[] = [
    "ESTOP_LATCHED",
    "FORBIDDEN",
    "GROUP_BUSY",
    "INCOMPATIBLE",
    "LEASE_BUSY",
    "NOT_BOUND",
    "NOT_READY",
  ];
  assert.deepEqual(refusals.filter((code) => errorCode(code) !== "FAILED").sort(), kept);
});

export async function wrong() {
  const joints = {
    kind: "joints",
    count: 2,
    fields: ["pos", "vel"],
    hz: 100,
    command: "position",
    safe: "hold",
  } as const;
  const robot = await connectRobot(
    defineRobot({
      name: "a",
      parts: {
        joints,
        cam: { kind: "camera", width: 8, height: 8, hz: 10 },
        grip: { kind: "gripper", hz: 10, command: "position", safe: "hold" },
        task: { kind: "text" },
      },
    }),
  );
  robot.publish("joints", { pos: [0, 0], vel: Float32Array.of(0, 0) });
  robot.publish("task", "go");
  // @ts-expect-error no such part
  robot.publish("elbow", 1);
  // @ts-expect-error a field is missing
  robot.publish("joints", { pos: [0, 0] });
  // @ts-expect-error a camera takes bytes
  robot.publish("cam", "jpeg");
  const grip = { command: (x: number) => x.toFixed(), safe: () => {} };
  // @ts-expect-error a commanded part has no safe handler
  await robot.control({ joints: { command: () => {} }, grip });
  // @ts-expect-error a commanded part has no handler
  await robot.control({ grip });
  await robot.control({
    joints: { command: () => {}, safe: () => {} },
    grip,
    // @ts-expect-error a camera is not commanded
    cam: { command: () => {}, safe: () => {} },
  });
  await robot.control({
    // @ts-expect-error a reading has every field
    joints: { read: () => ({ pos: [0, 0] }), command: () => {}, safe: () => {} },
    grip,
  });
  await robot.control({
    joints: {
      read: async () => ({ pos: [0, 0], vel: [0, 0] }),
      command: (q) => q[1].toFixed(),
      safe: () => {},
    },
    grip,
    cam: { read: () => new Uint8Array(192) },
  });
  // @ts-expect-error not a joint command
  defineRobot({ name: "b", parts: { joints: { ...joints, command: "delta" } } });
  defineRobot({
    name: "b",
    // @ts-expect-error a commanded part says how it stops
    parts: { joints: { kind: "joints", count: 2, hz: 1, command: "position" } },
  });
  // @ts-expect-error joints need names or a count
  defineRobot({ name: "b", parts: { joints: { kind: "joints", hz: 1 } } });
  // @ts-expect-error limits are on the field that is commanded
  defineRobot({ name: "b", parts: { joints: { ...joints, limits: { vel: [-1, 1] } } } });
  defineRobot({
    name: "b",
    parts: {
      joints: {
        ...joints,
        limits: {
          pos: [
            [-1, 1],
            [-2, 2],
          ],
        },
      },
    },
  });
  // @ts-expect-error a misspelt option
  defineRobot({ name: "b", parts: { joints: { kind: "joints", count: 2, cuont: 6, hz: 1 } } });
}
