// The browser client under Node, against a real gateway: the example robot, then a Node one
// (`mise run test:javascript:e2e`).
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, test } from 'node:test';
import { setTimeout as sleep } from 'node:timers/promises';
import { connect, Host, Robot } from '../../dist/node.js';

const TARGET = process.env.RLMESH_E2E_TARGET ?? new URL('../../../target/release', import.meta.url).pathname;
const TOKEN = randomBytes(24).toString('hex');
const PORT = 20_000 + Math.floor(Math.random() * 20_000);
const dir = mkdtempSync(join(tmpdir(), 'rlmesh-e2e-'));
const running = new Set();
let gatewayLog = '';

function start(program, args, env = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(join(TARGET, program), args, { stdio: ['ignore', 'pipe', 'pipe'], env: { ...process.env, RUST_LOG: 'warn', ...env } });
    running.add(child);
    let log = '';
    const read = (text) => {
      log += text;
      if (program === 'rlmesh-gateway') gatewayLog += text;
      if (log.includes('READY')) resolve(child);
    };
    child.stdout.on('data', read);
    child.stderr.on('data', read);
    child.once('exit', (code) => (running.delete(child), reject(new Error(`${program} exited ${code}: ${log}`))));
  });
}
const gatewayAt = (port, ...session) =>
  start('rlmesh-gateway', [...session, '--port', String(port), '--max-priority', 'operator', '--browsers', join(dir, 'none')], { RLMESH_GATEWAY_TOKEN: TOKEN, RUST_LOG: 'debug,zenoh=warn' });
const examples = ['--connect', `127.0.0.1:${PORT}`, '--session-file', join(dir, 'session')];

async function until(what, done) {
  for (let i = 0; i < 500; i++) {
    if (done()) return;
    await sleep(10);
  }
  assert.fail(`timed out waiting for ${what}`);
}
async function first(samples, wanted) {
  for await (const sample of samples) if (wanted(sample)) return sample;
}
/** The lease on `path`, once the one a dead connection held has lapsed. */
async function leased(session, path) {
  for (;;) {
    const lease = await session.lease(path).catch((e) => (e.code === 'LEASE_BUSY' ? null : Promise.reject(e)));
    if (lease) return lease;
    await sleep(20);
  }
}

let robot, gateway, session;
before(async () => {
  robot = await start('examples/web_robot', ['--listen-base', `127.0.0.1:${PORT}`, '--session-file', join(dir, 'session')]);
  gateway = await gatewayAt(PORT + 10, ...examples);
  session = await connect(`ws://127.0.0.1:${PORT + 10}`, { token: TOKEN, priority: 'operator' });
});
after(() => {
  session?.close();
  for (const child of running) child.kill('SIGKILL');
  rmSync(dir, { recursive: true, force: true });
});

test('a page reads joints and images, takes the arm, moves it and gives it back', async () => {
  assert.deepEqual([...session.parts.keys()].sort(), ['arm7/arm', 'arm7/gripper', 'arm7/scene/cam']);
  const image = await first(session.subscribe('arm7/scene/cam'), () => true);
  assert.deepEqual([...image.data.subarray(0, 2)], [0xff, 0xd8], 'a JPEG');
  const arm = await session.lease('arm7/arm');
  arm.drive([0.4, 0, 0, 0, 0, 0, 0]);
  const moved = await first(session.subscribe('arm7/arm'), (s) => Math.abs(s.data[0] - 0.4) < 0.01);
  assert.ok(Math.abs(moved.ageMs) < 1000, `one clock: ${moved.ageMs} ms old`);
  arm.release();
  await until('the policy to have it again', () => session.parts.get('arm7/arm').holder === 'controller');
});

test('an observer joins, reads, and may command nothing', async () => {
  using observer = await connect(`ws://127.0.0.1:${PORT + 10}`, { token: TOKEN, priority: 'observer' });
  assert.ok(await first(observer.subscribe('arm7/arm'), () => true));
  await assert.rejects(observer.lease('arm7/arm'));
});

test('a killed gateway ends the lease and stops the part; the reader goes on when it is back', async () => {
  const grip = await leased(session, 'arm7/gripper');
  grip.drive([0.8]);
  const played = session.subscribe('arm7/gripper', { applied: true });
  await first(session.subscribe('arm7/gripper', { applied: true }), (s) => s.mode === 'driving');
  gateway.kill('SIGKILL');
  assert.equal((await grip.ended).cause, 'disconnected');
  await until('the drop', () => !session.connected);
  const before = session.id;
  gateway = await gatewayAt(PORT + 10, ...examples);
  await until('the reconnect', () => session.connected);
  assert.notEqual(session.id, before);
  await first(played, (s) => s.mode === 'safe');
  const again = await leased(session, 'arm7/gripper');
  again.drive([0.2]);
  await first(session.subscribe('arm7/gripper', { applied: true }), (s) => s.mode === 'driving');
  again.release();
});

test("the session's end is told to every loop, and the gateway exits", async () => {
  const loop = first(session.subscribe('arm7/gripper'), () => false);
  const exited = new Promise((resolve) => gateway.once('exit', resolve));
  robot.kill('SIGKILL');
  await assert.rejects(loop, { code: 'ENDED' });
  assert.equal((await session.closed).code, 'ENDED');
  assert.equal(await exited, 0);
});

test('a page drives a Node robot, and an e-stop from the page stops its motor while its loop runs', async () => {
  await using host = await Host.open();
  await using cart = await Robot.connect('cart', { wheel: { kind: 'joints', count: 1, fields: ['pos'], hz: 100, command: 'velocity', safe: 'brake' } }, { session: host });
  await cart.arm();
  const calls = [];
  const loop = cart.control({ wheel: { command: ([v]) => calls.push(v), safe: (behaviour) => calls.push(behaviour) } }, { tick: () => cart.publish('wheel', 0) });
  writeFileSync(join(dir, 'address'), host.address, { mode: 0o600 });
  const served = await gatewayAt(PORT + 11, '--address-file', join(dir, 'address'));
  using page = await connect(`ws://127.0.0.1:${PORT + 11}`, { token: TOKEN, priority: 'operator' });
  const wheel = await page.lease('cart/wheel');
  wheel.drive([3]);
  await until('the wheel to turn', () => calls.at(-1) === 3);

  await page.estop('smoke');
  await until('the brake', () => calls.at(-1) === 'brake');
  assert.equal((await wheel.ended).cause, 'taken');
  await cart.close();
  await loop;
  assert.equal(calls.filter((c) => c === 'brake').length, 1);
  served.kill('SIGKILL');
});

test('a page keeps its part, and goes on driving it, while another robot joins and leaves', async () => {
  await using host = await Host.open();
  const parts = (count) => ({ arm: { kind: 'joints', count, fields: ['pos'], hz: 100, command: 'position', safe: 'hold' } });
  await using cart = await Robot.connect('cart', parts(1), { session: host });
  await cart.arm();
  const calls = [];
  const loop = cart.control({ arm: { command: ([v]) => calls.push(v), safe: (behaviour) => calls.push(behaviour) } }, { tick: () => cart.publish('arm', 0) });
  writeFileSync(join(dir, 'address'), host.address, { mode: 0o600 });
  const served = await gatewayAt(PORT + 11, '--address-file', join(dir, 'address'));
  using page = await connect(`ws://127.0.0.1:${PORT + 11}`, { token: TOKEN, priority: 'operator' });
  const arm = await page.lease('cart/arm');
  let ended = false;
  let other;
  void arm.ended.then(() => (ended = true));
  arm.drive([1]);
  await until('the arm to move', () => calls.at(-1) === 1);
  for (const [value, change] of [
    [2, async () => (other = await Robot.connect('other', parts(2), { session: host }))],
    [3, () => other.close()],
  ]) {
    await change();
    // A command after the change, so it travelled under the lease as it is now.
    await until('the page to see it', () => page.parts.has('other/arm') === (value === 2));
    arm.drive([value]);
    await until(`the arm to follow at ${value}`, () => calls.at(-1) === value);
    assert.equal(page.parts.get('cart/arm').holder, page.id);
  }
  assert.deepEqual([ended, arm.active, calls.includes('hold')], [false, true, false]);
  arm.release();

  // As a page posts it when it has not heard yet that the lease ended.
  const again = await leased(page, 'cart/arm');
  page.workers.get('control').post({ op: 'drive', id: arm.id, path: 'cart/arm', values: Float64Array.of(9), hz: 100 });
  again.drive([5]);
  await until('the arm to move for the new lease', () => calls.at(-1) === 5);
  assert.ok(!calls.includes(9), 'an ended lease drives nothing');
  await cart.close();
  await loop;
  served.kill('SIGKILL');
});

test('a Worker that cannot start fails connect at once, saying so', async () => {
  const wasmUrl = `file://${join(dir, 'empty.wasm')}`;
  writeFileSync(join(dir, 'empty.wasm'), Uint8Array.of(0, 0x61, 0x73, 0x6d, 1, 0, 0, 0));
  await assert.rejects(connect(`ws://127.0.0.1:${PORT}`, { wasmUrl }), { code: 'WORKER' });
});

test("the page's token never reaches the gateway's logs", () => {
  assert.match(gatewayLog, /browser attached/);
  assert.ok(!gatewayLog.includes(TOKEN));
});
