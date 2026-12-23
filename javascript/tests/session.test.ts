import assert from "node:assert/strict";
import { test } from "node:test";
import type { RLMeshError } from "../src/error.js";
import { Session, type Platform } from "../src/session.js";
import { defineRobot } from "../src/parts.js";
import type { ConnectOptions, PartInfo, RawSample } from "../src/types.js";
import type { FromWorker, ToWorker } from "../src/messages.js";

const field = (length: number) => ({
  name: "pos",
  dtype: "float32",
  shape: [length],
  unit: "rad",
  length,
});
const part = (path: string, more: Partial<PartInfo> = {}): PartInfo => ({
  path,
  robot: path.split("/")[0]!,
  kind: "joints",
  hz: 100,
  names: ["a", "b"],
  fields: [field(2)],
  bulk: false,
  ...more,
});
const ARM = part("arm7/arm", { command: { mode: "position", hz: 100, fields: [field(2)] } });
const CAM = part("arm7/cam", {
  kind: "camera",
  bulk: true,
  fields: [{ ...field(0), name: "image", shape: [6, 8, 3] }],
});
const CAMERA = { kind: "camera", width: 8, height: 6, hz: 100 } as const;
const JOINTS = {
  kind: "joints",
  names: ["a", "b"],
  fields: ["pos"],
  hz: 100,
  command: "position",
  safe: "hold",
} as const;
const arm7 = defineRobot({ name: "arm7", parts: { arm: JOINTS, cam: CAMERA } });
const state = (parts: PartInfo[]): FromWorker => ({
  op: "state",
  mode: "active",
  modeReason: "first_lease",
  parts,
});

/** Workers whose messages the test writes. Both sides have the real Worker's types. */
class Workers implements Platform {
  posted: Record<string, ToWorker[]> = {};
  stopped: string[] = [];
  emit: Record<string, (m: FromWorker) => void> = {};
  constructor(
    private answer: (m: ToWorker, emit: (m: FromWorker) => void) => void = (m, emit) =>
      "id" in m && emit({ op: "answer", id: m.id }),
  ) {}
  worker(name: string, onMessage: (m: FromWorker) => void) {
    this.posted[name] = [];
    this.emit[name] = onMessage;
    return {
      post: (m: ToWorker) => {
        this.posted[name]!.push(m);
        queueMicrotask(() => this.answer(m, onMessage));
      },
      terminate: () => void this.stopped.push(name),
    };
  }
  module = async () => ({}) as WebAssembly.Module;
  ops = (name: string) => this.posted[name]!.map((m) => m.op).slice(1);
}

async function join(workers = new Workers(), opts: ConnectOptions = {}) {
  const session = Session.open(workers, "ws://gw/", opts);
  await new Promise((r) => setImmediate(r));
  workers.emit.control!({ op: "attached", id: "web-1" });
  workers.emit.control!(state([ARM, CAM]));
  workers.emit.control!({ op: "ready" });
  return { workers, session: await session };
}
const sample = (seq: number, more: Partial<RawSample> = {}): RawSample => ({
  seq,
  capturedAt: 0,
  ageMs: 0,
  data: Float64Array.of(seq, -seq),
  ...more,
});
/** Lets a frame of the screen go by. */
const frame = () => new Promise((r) => setTimeout(r, 40));

test("connect resolves once the session is known, with a Worker for each class", async () => {
  const { workers, session } = await join(new Workers(), { token: "secret", priority: "operator" });
  assert.deepEqual(
    [session.id, session.mode, session.connected, [...session.parts.keys()]],
    ["web-1", "active", true, ["arm7/arm", "arm7/cam"]],
  );
  for (const channel of ["control", "state", "bulk"]) {
    const init = workers.posted[channel]![0]!;
    assert.ok(
      init.op === "init" &&
        init.url === `ws://gw/${channel}` &&
        init.token === "secret" &&
        init.priority === "operator",
    );
  }
  session.close();
  assert.deepEqual(workers.stopped, ["control", "state", "bulk"]);
  assert.equal(await session.closed, undefined);
});

test("connect fails with a code when nothing answers, or the token is refused", async () => {
  const silent = new Workers();
  const opening = Session.open(silent, "ws://gw", { timeoutMs: 20 });
  await new Promise((r) => setImmediate(r));
  silent.emit.control!({ op: "warning", reason: "attach refused" });
  await assert.rejects(
    opening,
    (e: RLMeshError) => e.code === "TIMEOUT" && /attach refused/.test(e.message),
  );
  assert.equal(silent.stopped.length, 3);
  const refused = new Workers(
    (m, emit) => m.op === "init" && emit({ op: "closed", code: 4401, reason: "", final: true }),
  );
  await assert.rejects(Session.open(refused, "ws://gw", {}), { code: "TOKEN" });
});

test("readers of one part share a subscription, and a slow one loses the oldest", async () => {
  const { workers, session } = await join();
  const { arm } = await session.robot(arm7);
  const [slow, other] = [arm.samples({ maxQueue: 2 }), arm.samples()];
  for (const seq of [1, 2, 3])
    workers.emit.state!({ op: "sample", path: "arm7/arm", sample: sample(seq) });
  const [a, b] = [(await slow.next()).value!, (await other.next()).value!];
  assert.deepEqual(
    [a.seq, slow.dropped, b.seq, b.value],
    [2, 1, 1, { pos: Float64Array.of(1, -1) }],
  );
  slow.close();
  other.close();
  assert.deepEqual(workers.ops("state"), ["subscribe", "unsubscribe"]);
  session.close();
});

test("watch shows the newest value once a frame, and stops", async () => {
  const { workers, session } = await join();
  const { arm } = await session.robot(arm7);
  const seen: number[] = [];
  const stop = arm.watch(({ pos }) => void seen.push(pos[0]));
  const send = (seq: number) =>
    workers.emit.state!({ op: "sample", path: "arm7/arm", sample: sample(seq) });
  [1, 2, 3].forEach(send);
  await frame();
  send(4);
  stop();
  send(5);
  await frame();
  assert.deepEqual(seen, [3]);
  assert.deepEqual(workers.ops("state"), ["subscribe", "unsubscribe"]);
  session.close();
});

test("an image is closed once every reader is done with it", async () => {
  const { workers, session } = await join();
  const { cam } = await session.robot(arm7);
  const closed: number[] = [];
  const drawn: unknown[] = [];
  const bitmap = (n: number) =>
    ({ width: 8, height: 6, close: () => closed.push(n) }) as unknown as ImageBitmap;
  const send = (seq: number) =>
    workers.emit.bulk!({
      op: "sample",
      path: "arm7/cam",
      sample: sample(seq, { data: new Uint8Array(3), image: bitmap(seq) }),
    });
  const canvas = {
    width: 1,
    height: 1,
    getContext: () => ({ drawImage: (image: unknown) => drawn.push(image) }),
  };
  cam.show(canvas as unknown as HTMLCanvasElement);
  const reader = cam.samples();
  send(1);
  send(2);
  assert.equal((await reader.next()).value!.seq, 2, "only the newest is kept");
  assert.deepEqual(closed, [1]);
  await frame();
  assert.deepEqual(
    [drawn.length, canvas.width, canvas.height, closed],
    [1, 8, 6, [1]],
    "drawn, and still the loop",
  );
  reader.close();
  assert.deepEqual(closed, [1, 2]);
  session.close();
});

test("an abort ends a reader, and `played` reads what the robot does with its commands", async () => {
  const { workers, session } = await join();
  const { arm } = await session.robot(arm7);
  const stop = new AbortController();
  const reader = arm.samples({ played: true, signal: stop.signal });
  assert.deepEqual(workers.posted.state!.at(-1), { op: "subscribe", path: "arm7/arm/_applied" });
  const next = reader.next();
  stop.abort();
  assert.equal((await next).done, true);
  assert.throws(
    () => session.parts.get("arm7/cam")!.samples({ played: true }),
    /takes no commands/,
  );
  session.close();
});

test("a part is taken, driven and lost, and a page can render each", async () => {
  const { workers, session } = await join();
  const { arm } = await session.robot(arm7);
  assert.throws(() => arm.drive([1, 2]), { code: "NOT_YOURS", message: /take it first/ });
  const both = [arm.take(), arm.take()];
  await Promise.all(both);
  await arm.take();
  assert.equal(workers.ops("control").filter((op) => op === "lease").length, 1, "asked for once");
  assert.throws(() => arm.drive([1]), /arm7\/arm has 1 numbers, not 2/);
  assert.throws(() => arm.drive([1, NaN]), { name: "RangeError", message: /arm7\/arm.*NaN/ });
  assert.throws(() => arm.drive({ pos: [Infinity, 0] } as any), /Infinity/);
  assert.throws(() => arm.drive(["fast", 1] as any), {
    name: "TypeError",
    message: 'arm7/arm[0] is "fast", and takes a number',
  });
  assert.throws(() => arm.drive(undefined as any), /arm7\/arm is missing/);
  // @ts-expect-error a part is released, not driven with nothing
  assert.throws(() => arm.drive(null), {
    name: "TypeError",
    message: "arm7/arm takes no null: call release() to give the part back",
  });
  assert.throws(() => arm.drive([1, 2], { hz: 5 }), RangeError);
  arm.drive([1, 2], { hz: 50 });
  const drive = workers.posted.control!.at(-1)!;
  assert.ok(drive.op === "drive" && drive.hz === 50);
  assert.deepEqual(drive.values, Float64Array.of(1, 2));
  assert.deepEqual([arm.yours, arm.lost], [true, undefined]);
  workers.emit.control!({
    op: "lease_ended",
    id: drive.id,
    cause: "taken",
    reason: "preempted by op",
  });
  assert.deepEqual([arm.yours, arm.lost], [false, { cause: "taken", reason: "preempted by op" }]);
  assert.throws(() => arm.drive([1, 2]), { code: "NOT_YOURS", message: /preempted by op/ });
  await arm.take();
  assert.deepEqual([arm.yours, arm.lost], [true, undefined]);
  arm.release();
  assert.deepEqual([arm.yours, arm.lost], [false, undefined]);
  await assert.rejects(session.parts.get("arm7/cam")!.take(), /takes no commands/);
  session.close();
});

test("a part given back can be taken again at once, and news of the old lease does not end the new", async () => {
  const { workers, session } = await join();
  const { arm } = await session.robot(arm7);
  await arm.take();
  const first = workers.posted.control!.at(-1) as { id: number };
  arm.release();
  await arm.take();
  workers.emit.control!({ op: "lease_ended", id: first.id, cause: "taken", reason: "late" });
  assert.ok(arm.yours);
  session.close();
});

test("a refused subscription throws in its loop", async () => {
  const { workers, session } = await join();
  const next = session.parts.get("arm7/arm")!.samples().next();
  workers.emit.state!({
    op: "refused",
    path: "arm7/arm",
    reason: "over the cap of 32 subscriptions",
  });
  await assert.rejects(next, /over the cap/);
  session.close();
});

test("a refusal carries the host's code, and a request dies with its connection", async () => {
  const refusing = new Workers(
    (m, emit) =>
      m.op === "lease" && emit({ op: "answer", id: m.id, error: "held by op", code: "LEASE_BUSY" }),
  );
  const { workers, session } = await join(refusing);
  const { arm } = await session.robot(arm7);
  await assert.rejects(arm.take(), { code: "LEASE_BUSY", message: "held by op" });
  assert.equal(arm.yours, false);
  const arming = session.arm();
  workers.emit.control!({ op: "closed", code: 1006, reason: "", final: false });
  await assert.rejects(arming, { code: "DISCONNECTED" });
  assert.equal(session.connected, false);
  session.close();
});

test("a part outlives its robot, which finds its readers when it comes back", async () => {
  const { workers, session } = await join();
  const { arm } = await session.robot(arm7);
  await arm.take();
  const reader = arm.samples();
  let renders = 0;
  const stop = session.onChange(() => renders++);
  assert.equal(renders, 1, "once at the start");
  workers.emit.control!(state([part("other/arm")]));
  assert.deepEqual(
    [arm.present, arm.yours, arm.lost?.cause, session.parts.has("arm7/arm")],
    [false, false, "left", false],
  );
  workers.emit.control!(state([{ ...ARM, holder: "op" }, CAM]));
  assert.deepEqual(
    [arm.present, arm.holder, (session.parts.get("arm7/arm") as unknown) === arm],
    [true, "op", true],
  );
  workers.emit.state!({ op: "sample", path: "arm7/arm", sample: sample(7) });
  assert.equal((await reader.next()).value!.seq, 7);
  stop();
  const before = renders;
  workers.emit.control!(state([ARM, CAM]));
  assert.equal(renders, before);
  session.close();
});

test("a robot that is not as described is refused, saying where", async () => {
  const { session } = await join(new Workers(), { timeoutMs: 20 });
  const wrong = {
    'arm7/arm has the joints ["a","b"], and ["b","a"] in its description': {
      arm: { ...JOINTS, names: ["b", "a"] },
    },
    'arm7/arm has the command "position", and "velocity" in its description': {
      arm: { ...JOINTS, command: "velocity" },
    },
    'arm7/arm has the kind "joints", and "gripper" in its description': {
      arm: { ...JOINTS, kind: "gripper" },
    },
    'arm7/arm has the fields ["pos"], and ["pos","vel"] in its description': {
      arm: { ...JOINTS, fields: undefined },
    },
    "arm7/arm has the rate 100, and 50 in its description": { arm: { ...JOINTS, hz: 50 } },
    "arm7/cam has the image size [8,6], and [8,8] in its description": {
      cam: { ...CAMERA, height: 8 },
    },
  };
  for (const [message, parts] of Object.entries(wrong))
    await assert.rejects(session.robot({ name: "arm7", parts: parts as any }), {
      name: "RangeError",
      message,
    });
  await assert.rejects(session.robot({ name: "arm7", parts: { tool: JOINTS } }), {
    code: "TIMEOUT",
    message: "arm7 is not in the session: arm7/tool is missing",
  });
  const waiting = assert.rejects(session.robot({ name: "arm9", parts: { arm: JOINTS } }), {
    code: "CLOSED",
  });
  session.close();
  await waiting;
});

test("session.robot waits for the robot to join", async () => {
  const { workers, session } = await join();
  const waiting = session.robot(defineRobot({ name: "late", parts: { arm: JOINTS } }));
  workers.emit.control!(state([ARM, CAM, { ...ARM, path: "late/arm", robot: "late" }]));
  assert.equal((await waiting).arm.path, "late/arm");
  session.close();
});

test("a listener that throws takes nothing from the others, and its error is not swallowed", async (t) => {
  const { session } = await join();
  const { arm } = await session.robot(arm7);
  const thrown: unknown[] = [];
  const later = queueMicrotask;
  t.mock.method(globalThis, "queueMicrotask", (f: () => void) =>
    later(() => {
      try {
        f();
      } catch (error) {
        thrown.push(error);
      }
    }),
  );
  const slip = new Error("a slip in render");
  session.onChange(() => {
    if (arm.yours) throw slip;
  });
  let heard = false;
  session.onChange(() => (heard = arm.yours));
  await arm.take();
  assert.deepEqual([arm.yours, heard, thrown[0]], [true, true, slip]);
  session.close();
});

test("a loop over a session that is over ends, or throws what ended it", async () => {
  const { session } = await join();
  const { arm } = await session.robot(arm7);
  session.close();
  assert.equal((await arm.samples().next()).done, true);
  const { workers, session: ended } = await join();
  const parts = await ended.robot(arm7);
  workers.emit.control!({ op: "closed", code: 4410, reason: "host_lost", final: true });
  await assert.rejects(parts.arm.samples().next(), { code: "ENDED" });
});

test("a crashed Worker and an ended session throw in every open loop", async () => {
  for (const [message, code] of [
    [{ op: "fatal", reason: "unreachable" }, "WORKER"],
    [{ op: "closed", code: 4410, reason: "host_lost", final: true }, "ENDED"],
  ] as [FromWorker, string][]) {
    const { workers, session } = await join();
    const { arm } = await session.robot(arm7);
    await arm.take();
    const seen: number[] = [];
    const loop = (async () => {
      for await (const s of arm.samples()) seen.push(s.seq);
    })();
    workers.emit.state!({ op: "sample", path: "arm7/arm", sample: sample(1) });
    await new Promise((r) => setImmediate(r));
    workers.emit.control!(message);
    await assert.rejects(loop, { code });
    assert.deepEqual(seen, [1]);
    assert.equal((await session.closed)!.code, code);
    assert.equal(session.ended?.code, code);
    assert.deepEqual([arm.yours, arm.lost?.cause], [false, "closed"]);
    await assert.rejects(session.arm(), { code: "CLOSED" });
    assert.equal(workers.stopped.length, 3);
  }
});
