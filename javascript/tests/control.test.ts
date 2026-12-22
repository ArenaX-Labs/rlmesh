// `Robot.control` over a scripted addon: what the hardware is told, whatever ends the loop.
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, test } from 'node:test';
import { SessionError } from '../src/error.js';
import { Robot, type ControlOptions } from '../src/robot.js';

type Due = { path: string; value?: { name: string; dtype: string; data: Uint8Array }[]; safe?: string; handover?: string[] } | Error | null;
const state: { dues: Due[]; log: string[] } = ((globalThis as any).scripted = { dues: [], log: [] });
const dir = mkdtempSync(join(tmpdir(), 'rlmesh-control-'));
after(() => rmSync(dir, { recursive: true, force: true }));
process.env.RLMESH_NATIVE = join(dir, 'addon.cjs');
writeFileSync(
  process.env.RLMESH_NATIVE,
  `const { dues, log } = globalThis.scripted;
module.exports = {
  version: () => 'test',
  NativeRate: class { sleep() { return new Promise((r) => setImmediate(r)); } },
  connectRobot: async () => ({
    fields: {}, due: (path) => {
      globalThis.scripted.asked?.push(path);
      const due = dues.shift() ?? null;
      if (due instanceof Error) throw due;
      return due;
    },
    clearEstop: async () => { throw new Error('FORBIDDEN\\ncart-2 latched this e-stop'); }, handoverDone: () => log.push('handover done'), close: async () => log.push('left'),
  }),
};`,
);

const command = (path: string, x: number): Due => ({ path, value: [{ name: 'pos', dtype: 'float32', data: new Uint8Array(Float32Array.of(x).buffer) }] });
const joints = { kind: 'joints', count: 1, hz: 100, command: 'velocity', safe: 'brake' } as const;

/** Runs a wheel's loop on `dues`, and `then` once they are played. */
async function play(dues: Due[], then: (stop: AbortController, robot: Robot<any>) => unknown, more: { tick?: () => void; command?: () => void; safe?: () => void } = {}) {
  state.dues.splice(0, Infinity, ...dues);
  state.log.length = 0;
  const stop = new AbortController();
  const robot = await Robot.connect('cart', { wheel: joints });
  const opts: ControlOptions = {
    signal: stop.signal,
    tick: () => {
      more.tick?.();
      if (!state.dues.length) return then(stop, robot);
    },
  };
  const handler = {
    command: (v: Float32Array) => (state.log.push(`go ${v[0]}`), more.command?.()),
    safe: (behaviour: string) => (state.log.push(behaviour), more.safe?.()),
  };
  const ended = await robot.control({ wheel: handler }, opts).then(() => 'resolved', (e: Error) => e.message);
  return { ended, log: [...state.log] };
}

test('a moving part is braked once before the loop ends, whatever ends it', async () => {
  const abort = (stop: AbortController) => stop.abort();
  assert.deepEqual(await play([command('wheel', 3)], abort), { ended: 'resolved', log: ['go 3', 'brake'] });
  assert.deepEqual(await play([command('wheel', 3)], (_, robot) => robot.close()), { ended: 'resolved', log: ['go 3', 'brake', 'left'] });
  let reads = 0;
  const sensor = () => {
    if (++reads > 1) throw new Error('sensor');
  };
  assert.deepEqual(await play([command('wheel', 3)], abort, { tick: sensor }), { ended: 'sensor', log: ['go 3', 'brake'] });
  const bus = () => {
    throw new Error('bus');
  };
  assert.deepEqual(await play([command('wheel', 3)], abort, { command: bus }), { ended: 'bus', log: ['go 3', 'brake'] });
});

test('an e-stop, which names no part, brakes at once and the loop goes on', async () => {
  const seen = await play([command('wheel', 3), { path: '', safe: 'brake' }, { path: '', safe: 'brake' }, command('wheel', 1)], (stop) => stop.abort());
  assert.deepEqual(seen.log, ['go 3', 'brake', 'go 1', 'brake']);
});

test('a brake that fails is tried again, and its error is the one reported', async () => {
  let failures = 1;
  const safe = () => {
    if (failures--) throw new Error('bus');
  };
  assert.deepEqual(await play([command('wheel', 3), { path: 'wheel', safe: 'brake' }], (stop) => stop.abort(), { safe }), { ended: 'bus', log: ['go 3', 'brake', 'brake'] });
});

test('a brake that fails once the loop is over is tried again, and one that keeps failing is reported', async () => {
  let failures = 1;
  const once = () => {
    if (failures--) throw new Error('bus');
  };
  const abort = (stop: AbortController) => stop.abort();
  assert.deepEqual(await play([command('wheel', 3)], abort, { safe: once }), { ended: 'bus', log: ['go 3', 'brake', 'brake'] });
  const never = () => {
    throw new Error('bus');
  };
  assert.match((await play([command('wheel', 3)], abort, { safe: never })).ended, /^wheel may still be moving: safe failed \(Error: bus\)$/);
});

test('a robot whose name was taken brakes, and then control says so', async () => {
  const taken = new Error('NAME_TAKEN\nanother process joined as robot cart');
  state.dues.splice(0, Infinity, command('wheel', 3), { path: 'wheel', safe: 'brake' }, taken);
  state.log.length = 0;
  const robot = await Robot.connect('cart', { wheel: joints });
  const wheel = { command: () => state.log.push('go'), safe: (behaviour: string) => state.log.push(behaviour) };
  await assert.rejects(robot.control({ wheel }), (e) => e instanceof SessionError && e.code === 'NAME_TAKEN' && e.message === 'another process joined as robot cart');
  assert.deepEqual(state.log, ['go', 'brake']);
});

test('a refused clear says who holds the stop', async () => {
  const robot = await Robot.connect('cart', { wheel: joints });
  await assert.rejects(robot.clearEstop(), { name: 'SessionError', code: 'FORBIDDEN', message: 'cart-2 latched this e-stop' });
});

test('close waits for a command in flight, and brakes after it', async () => {
  state.dues.splice(0, Infinity, command('wheel', 3));
  state.log.length = 0;
  const robot = await Robot.connect('cart', { wheel: joints });
  let written = () => {};
  const writing = new Promise<void>((started) => {
    void robot.control({
      wheel: { command: () => (started(), new Promise<void>((r) => (written = () => (state.log.push('written'), r())))), safe: () => state.log.push('brake') },
    });
  });
  await writing;
  await assert.rejects(robot.control({ wheel: { command: () => {}, safe: () => {} } }), /already has a control loop/);
  const closed = robot.close().then(() => state.log.push('closed'));
  await new Promise((r) => setImmediate(r));
  written();
  await closed;
  assert.deepEqual(state.log, ['brake', 'left', 'written', 'brake', 'closed']);
});

test('a part named like a group is asked for itself', async () => {
  const asked: string[] = [];
  (globalThis as any).scripted.asked = asked;
  const robot = await Robot.connect('two', { base: joints, tool: { ...joints, group: 'base' } });
  const stop = new AbortController();
  const handler = { command: () => {}, safe: () => {} };
  await robot.control({ base: handler, tool: handler }, { signal: stop.signal, tick: () => void (asked.length >= 2 && stop.abort()) });
  assert.deepEqual(asked, ['base', 'tool']);
});

test('a part nobody commanded is not told to be safe', async () => {
  assert.deepEqual(await play([{ path: 'wheel', safe: 'brake' }], (stop) => stop.abort()), { ended: 'resolved', log: [] });
});

test('no command follows an abort inside a tick', async () => {
  const seen = await play([null], (stop) => {
    state.dues.push(command('wheel', 9));
    stop.abort();
  });
  assert.deepEqual(seen.log, []);
});

test('a group is asked once a tick, and its old part is safe before the new one moves', async () => {
  state.dues.splice(0, Infinity, command('arm', 1), { path: 'tool', handover: ['g', 'arm', 'tool'] }, command('tool', 2));
  state.log.length = 0;
  const robot = await Robot.connect('two', { arm: { ...joints, group: 'g', safe: 'hold' }, tool: { ...joints, group: 'g', safe: 'hold' } });
  const part = (name: string) => ({ command: (v: Float32Array) => state.log.push(`${name} ${v[0]}`), safe: () => state.log.push(`${name} safe`) });
  const stop = new AbortController();
  await robot.control({ arm: part('arm'), tool: part('tool') }, { signal: stop.signal, tick: () => void (state.dues.length || stop.abort()) });
  assert.deepEqual(state.log, ['arm 1', 'arm safe', 'handover done', 'tool 2', 'tool safe']);
});

test('a handler missing at run time is refused before anything moves', async () => {
  const robot = await Robot.connect('cart', { wheel: joints });
  await assert.rejects(robot.control({ wheel: { command: () => {} } } as any), /needs a command and a safe handler for wheel/);
});
