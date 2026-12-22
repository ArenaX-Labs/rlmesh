// Calls that must not compile (`mise run typecheck:javascript`), and the refusal codes the host can send.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import type { ErrorCode } from "../src/error.js";
import { connectRobot, defineRobot } from "../src/node.js";

const HOST = {
  BUSY: 0,
  ESTOP_LATCHED: 0,
  EXPIRED: 0,
  FORBIDDEN: 0,
  GROUP_BUSY: 0,
  INCOMPATIBLE: 0,
  INVALID_REQUEST: 0,
  INVALID_TRANSITION: 0,
  LEASE_BUSY: 0,
  NOT_ATTACHED: 0,
  NOT_AUTHORIZED: 0,
  NOT_BOUND: 0,
  NOT_PRESENT: 0,
  NOT_READY: 0,
  STALE_EPOCH: 0,
  STALE_TOKEN: 0,
  UNAUTHENTICATED: 0,
  UNKNOWN_PATH: 0,
  UNSUPPORTED: 0,
} satisfies Partial<Record<ErrorCode, 0>>;

test("the error codes include every one of the host's refusals", () => {
  const proto = readFileSync(
    "../crates/rlmesh-protocol/proto/rlmesh/session/v2/session.proto",
    "utf8",
  );
  const names = [...proto.matchAll(/^\s*CTL_STATUS_([A-Z_]+) = \d+;/gm)]
    .map((m) => m[1]!)
    .filter((n) => n !== "UNSPECIFIED" && n !== "OK");
  assert.deepEqual(names.sort(), Object.keys(HOST).sort());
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
