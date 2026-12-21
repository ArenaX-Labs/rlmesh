// `Robot.control` over a scripted addon: what the hardware is told, whatever ends the loop.
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, test } from 'node:test';
import { Robot, type ControlOptions } from '../src/robot.js';

type Due = { path: string; value?: { name: string; dtype: string; data: Uint8Array }[]; safe?: string; handover?: string[] } | null;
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
    fields: {}, due: () => dues.shift() ?? null, handoverDone: () => log.push('handover done'), close: async () => log.push('left'),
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
