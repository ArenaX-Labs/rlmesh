import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { SessionError } from '../src/error.js';
import { Session, type Platform } from '../src/session.js';
import type { ConnectOptions, RemotePart, Sample } from '../src/types.js';
import type { FromWorker, ToWorker } from '../src/worker.js';

const field = (length: number) => ({ name: 'pos', dtype: 'float32', shape: [length], unit: 'rad', offset: 0, length });
const part = (path: string, more: Partial<RemotePart> = {}): RemotePart => ({ path, robot: path.split('/')[0]!, kind: 'joints', hz: 100, fields: [field(2)], bulk: false, ...more });
const ARM = part('arm7/arm', { command: { mode: 'position', hz: 100, fields: [field(2)] } });
const CAM = part('arm7/cam', { kind: 'camera', bulk: true });
const state = (parts: RemotePart[]): FromWorker => ({ op: 'state', mode: 'active', modeReason: 'first_lease', parts });

/** Workers whose messages the test writes. Both sides have the real Worker's types. */
class Workers implements Platform {
  posted: Record<string, ToWorker[]> = {};
  stopped: string[] = [];
  emit: Record<string, (m: FromWorker) => void> = {};
  constructor(private answer: (m: ToWorker, emit: (m: FromWorker) => void) => void = (m, emit) => 'id' in m && emit({ op: 'answer', id: m.id })) {}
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
  const session = Session.open(workers, 'ws://gw/', opts);
  await new Promise((r) => setImmediate(r));
  workers.emit.control!({ op: 'attached', id: 'web-1' });
  workers.emit.control!(state([ARM, CAM]));
  workers.emit.control!({ op: 'ready' });
  return { workers, session: await session };
}
const sample = (seq: number, more: Partial<Sample> = {}): Sample => ({ seq, capturedAt: 0, ageMs: 0, data: Float64Array.of(seq), ...more });

test('connect resolves once the session is known, with a Worker for each class', async () => {
  const { workers, session } = await join(new Workers(), { token: 'secret', priority: 'operator' });
  assert.deepEqual([session.id, session.mode, session.connected, [...session.parts.keys()]], ['web-1', 'active', true, ['arm7/arm', 'arm7/cam']]);
  for (const cls of ['control', 'state', 'bulk']) {
    const init = workers.posted[cls]![0]!;
    assert.ok(init.op === 'init' && init.url === `ws://gw/${cls}` && init.token === 'secret' && init.priority === 'operator');
  }
  session.close();
  assert.deepEqual(workers.stopped, ['control', 'state', 'bulk']);
  assert.equal(await session.closed, undefined);
});

test('connect fails with a code when nothing answers, or the token is refused', async () => {
  const silent = new Workers();
  const opening = Session.open(silent, 'ws://gw', { timeoutMs: 20 });
  await new Promise((r) => setImmediate(r));
  silent.emit.control!({ op: 'warning', reason: 'attach refused' });
  await assert.rejects(opening, (e: SessionError) => e.code === 'TIMEOUT' && /attach refused/.test(e.message));
  assert.equal(silent.stopped.length, 3);
  const refused = new Workers((m, emit) => m.op === 'init' && emit({ op: 'closed', code: 4401, reason: '', final: true }));
  await assert.rejects(Session.open(refused, 'ws://gw', {}), { code: 'TOKEN' });
});

test('readers of one part share a subscription and own their samples; a slow one loses the oldest', async () => {
  const { workers, session } = await join();
  const [slow, other] = [session.subscribe('arm7/arm', { maxQueue: 2 }), session.subscribe('arm7/arm')];
  for (const seq of [1, 2, 3]) workers.emit.state!({ op: 'sample', path: 'arm7/arm', sample: sample(seq) });
  const [a, b] = [(await slow.next()).value as Sample, (await other.next()).value as Sample];
  assert.deepEqual([a.seq, slow.dropped, b.seq], [2, 1, 1]);
  assert.notEqual(a.data.buffer, b.data.buffer);
  slow.close();
  other.close();
  assert.deepEqual(workers.ops('state'), ['subscribe', 'unsubscribe']);
  session.close();
});

test('a camera keeps only the newest image and closes those it drops', async () => {
  const { workers, session } = await join();
  const closed: number[] = [];
  const image = (n: number) => ({ close: () => closed.push(n) }) as unknown as ImageBitmap;
  const camera = session.subscribe('arm7/cam');
  for (const seq of [1, 2]) workers.emit.bulk!({ op: 'sample', path: 'arm7/cam', sample: sample(seq, { image: image(seq) }) });
  assert.equal((await camera.next()).value!.seq, 2);
  assert.deepEqual(closed, [1]);
  camera.close();
  session.close();
});

test('an abort ends a reader, and `applied` reads what the robot plays', async () => {
  const { workers, session } = await join();
  const stop = new AbortController();
  const reader = session.subscribe('arm7/arm', { applied: true, signal: stop.signal });
  assert.deepEqual(workers.posted.state!.at(-1), { op: 'subscribe', path: 'arm7/arm/_applied' });
  const next = reader.next();
  stop.abort();
  assert.equal((await next).done, true);
  session.close();
});

test('a lease drives, refuses what does not fit, and says how it ended', async () => {
  const { workers, session } = await join();
  const lease = await session.lease('arm7/arm');
  await assert.rejects(session.lease('arm7/arm'), { code: 'LEASE_HELD' });
  assert.throws(() => lease.drive([1]), RangeError);
  assert.throws(() => lease.drive([1, 2], { hz: 5 }), RangeError);
  lease.drive([1, 2], { hz: 50 });
  const drive = workers.posted.control!.at(-1)!;
  assert.ok(drive.op === 'drive' && drive.id === lease.id && drive.hz === 50);
  assert.deepEqual(drive.values, Float64Array.of(1, 2));
  workers.emit.control!({ op: 'lease_ended', id: lease.id, cause: 'taken', reason: 'preempted by op' });
  assert.deepEqual([await lease.ended, lease.active], [{ cause: 'taken', reason: 'preempted by op' }, false]);
  assert.throws(() => lease.drive([1, 2]), { code: 'LEASE_ENDED' });
  using again = await session.lease('arm7/arm');
  assert.ok(again.active);
  await assert.rejects(session.lease('arm7/cam'), /takes no commands/);
  session.close();
  assert.equal((await again.ended).cause, 'released');
});

test('a lease given back can be taken again at once, and news of the old one does not end the new', async () => {
  const { workers, session } = await join();
  const old = await session.lease('arm7/arm');
  old.release();
  const lease = await session.lease('arm7/arm');
  workers.emit.control!({ op: 'lease_ended', id: old.id, cause: 'taken', reason: 'late' });
  assert.ok(lease.active);
  session.close();
});

test('a refused subscription throws in its loop', async () => {
  const { workers, session } = await join();
  const next = session.subscribe('arm7/arm').next();
  workers.emit.state!({ op: 'refused', path: 'arm7/arm', reason: 'over the cap of 32 subscriptions' });
  await assert.rejects(next, /over the cap/);
  assert.throws(() => session.subscribe('arm7/cam', { applied: true }), /takes no commands/);
  session.close();
});

test("a refusal carries the host's code, and a request dies with its connection", async () => {
  const refusing = new Workers((m, emit) => m.op === 'lease' && emit({ op: 'answer', id: m.id, error: 'held by op', code: 'LEASE_BUSY' }));
  const { workers, session } = await join(refusing);
  await assert.rejects(session.lease('arm7/arm'), { code: 'LEASE_BUSY', message: 'held by op' });
  const arming = session.arm();
  workers.emit.control!({ op: 'closed', code: 1006, reason: '', final: false });
  await assert.rejects(arming, { code: 'DISCONNECTED' });
  assert.equal(session.connected, false);
  session.close();
});

test('a robot that leaves ends its readers and leases, and the session goes on', async () => {
  const { workers, session } = await join();
  const lease = await session.lease('arm7/arm');
  const reader = session.subscribe('arm7/arm').next();
  let changes = 0;
  const stop = session.onChange(() => changes++);
  workers.emit.control!(state([part('other/arm')]));
  assert.equal((await reader).done, true);
  assert.equal((await lease.ended).cause, 'taken');
  stop();
  workers.emit.control!(state([ARM]));
  assert.equal(changes, 1);
  session.close();
});

test('a crashed Worker and an ended session throw in every open loop', async () => {
  for (const [message, code] of [[{ op: 'fatal', reason: 'unreachable' }, 'WORKER'], [{ op: 'closed', code: 4410, reason: 'host_lost', final: true }, 'ENDED']] as [FromWorker, string][]) {
    const { workers, session } = await join();
    const lease = await session.lease('arm7/arm');
    const seen: number[] = [];
    const loop = (async () => {
      for await (const s of session.subscribe('arm7/arm')) seen.push(s.seq);
    })();
    workers.emit.state!({ op: 'sample', path: 'arm7/arm', sample: sample(1) });
    await new Promise((r) => setImmediate(r));
    workers.emit.control!(message);
    await assert.rejects(loop, { code });
    assert.deepEqual(seen, [1]);
    assert.equal(((await session.closed) as SessionError).code, code);
    assert.equal((await lease.ended).cause, 'closed');
    await assert.rejects(session.arm(), { code: 'CLOSED' });
    assert.equal(workers.stopped.length, 3);
  }
});
