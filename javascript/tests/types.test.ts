// Calls that must not compile (`mise run typecheck:javascript`), and the refusal codes the host can send.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import type { SessionErrorCode } from '../src/error.js';
import { Robot } from '../src/robot.js';

const HOST = {
  BUSY: 0, ESTOP_LATCHED: 0, EXPIRED: 0, FORBIDDEN: 0, GROUP_BUSY: 0, INCOMPATIBLE: 0, INVALID_REQUEST: 0, INVALID_TRANSITION: 0, LEASE_BUSY: 0, NOT_ATTACHED: 0,
  NOT_AUTHORIZED: 0, NOT_BOUND: 0, NOT_PRESENT: 0, NOT_READY: 0, STALE_EPOCH: 0, STALE_TOKEN: 0, UNAUTHENTICATED: 0, UNKNOWN_PATH: 0, UNSUPPORTED: 0,
} satisfies Partial<Record<SessionErrorCode, 0>>;

test("the error codes include every one of the host's refusals", () => {
  const proto = readFileSync('../crates/rlmesh-protocol/proto/rlmesh/session/v2/session.proto', 'utf8');
  const names = [...proto.matchAll(/^\s*CTL_STATUS_([A-Z_]+) = \d+;/gm)].map((m) => m[1]!).filter((n) => n !== 'UNSPECIFIED' && n !== 'OK');
  assert.deepEqual(names.sort(), Object.keys(HOST).sort());
});

export async function wrong() {
  const arm = { kind: 'joints', count: 2, fields: ['pos', 'vel'], hz: 100, command: 'position', safe: 'hold' } as const;
  const robot = await Robot.connect('a', { arm, cam: { kind: 'camera', width: 8, height: 8, hz: 10 }, grip: { kind: 'gripper', hz: 10, command: 'position', safe: 'hold' }, task: { kind: 'text' } });
  robot.publish('arm', { pos: [0, 0], vel: Float32Array.of(0, 0) });
  robot.publish('task', 'go');
  // @ts-expect-error no such part
  robot.publish('elbow', 1);
  // @ts-expect-error a field is missing
  robot.publish('arm', { pos: [0, 0] });
  // @ts-expect-error a camera takes bytes
  robot.publish('cam', 'jpeg');
  // @ts-expect-error a commanded part has no safe handler
  await robot.control({ arm: { command: () => {} }, grip: { command: () => {}, safe: () => {} } });
  // @ts-expect-error a commanded part has no handler
  await robot.control({ arm: { command: () => {}, safe: () => {} } });
  await robot.control({ arm: { command: (q) => q.fill(0), safe: () => {} }, grip: { command: (x) => x.toFixed(), safe: () => {} } });
  // @ts-expect-error not a joint command
  await Robot.connect('b', { arm: { ...arm, command: 'delta' } });
  // @ts-expect-error a commanded part says how it stops
  await Robot.connect('b', { arm: { kind: 'joints', count: 2, hz: 1, command: 'position' } });
  // @ts-expect-error joints need names or a count
  await Robot.connect('b', { arm: { kind: 'joints', hz: 1 } });
  // @ts-expect-error a misspelt option
  await Robot.connect('b', { arm: { kind: 'joints', count: 2, cuont: 6, hz: 1 } });
}
