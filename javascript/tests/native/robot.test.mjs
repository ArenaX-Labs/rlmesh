// A Node robot, host and recorder over the real addon (`mise run test:javascript:native`).
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { connect as tcpConnect, createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, test } from 'node:test';
import { setTimeout as sleep } from 'node:timers/promises';
import { inspect } from 'node:util';

const REPO = new URL('../../../', import.meta.url).pathname;
const DIST = new URL('../../dist/node.js', import.meta.url).href;
const dir = mkdtempSync(join(tmpdir(), 'rlmesh-native-'));
after(() => rmSync(dir, { recursive: true, force: true }));

const freePort = () =>
  new Promise((resolve) => {
    const probe = createServer().listen(0, '127.0.0.1', () => {
      const { port } = probe.address();
      probe.close(() => resolve(port));
    });
  });
const listening = (port) =>
  new Promise((resolve) => {
    const socket = tcpConnect(port, '127.0.0.1');
    socket.once('connect', () => (socket.destroy(), resolve(true)));
    socket.once('error', () => resolve(false));
  });
async function until(what, done) {
  for (let i = 0; i < 1000; i++) {
    if (await done()) return;
    await sleep(10);
  }
  assert.fail(`timed out waiting for ${what}`);
}

// A local session of this file's own.
const PORT = await freePort();
process.env.RLMESH_PORT = String(PORT);
process.env.RLMESH_STATE_DIR = join(dir, 'state');
const { Host, Robot, SessionError, SessionRecorder } = await import(DIST);
const ARM = { kind: 'joints', count: 2, fields: ['pos', 'vel'], hz: 100, command: 'position', safe: 'hold', holdMaxMs: 200 };
const PARTS = { arm: ARM, gripper: { kind: 'gripper', hz: 100, command: 'position', safe: 'hold' }, cam: { kind: 'camera', width: 16, height: 8, hz: 20, encoding: 'jpeg' }, task: { kind: 'text' } };

test('a Python controller drives a Node robot, which holds when it stops', async () => {
  const session = `127.0.0.1:${await freePort()}`;
  await using robot = await Robot.connect('arm7', { arm: ARM, gripper: PARTS.gripper }, { session });
  await robot.arm();
  const python = spawn('uv', ['run', '--no-sync', 'python', join(REPO, 'javascript/tests/native/drive.py'), session], { cwd: REPO, stdio: ['ignore', 'pipe', 'inherit'] });
  let read = '';
  python.stdout.on('data', (d) => (read += d));
  let pos = Float32Array.of(0.1, 0.2);
  let opening = 1;
  const calls = [];
  const stop = new AbortController();
  python.once('close', () => stop.abort());
  await robot.control(
    {
      arm: { command: (q) => (calls.push('go'), (pos = q)), safe: (b) => calls.push(b) },
      gripper: { command: (x) => (opening = x), safe: () => {} },
    },
    { tick: () => (robot.publish('arm', { pos, vel: [0, 0] }), robot.publish('gripper', opening)), signal: stop.signal },
  );
  assert.deepEqual([[...pos], opening], [[0.5, 0.25], 0.75], 'the arrays and the number arrived as sent');
  assert.deepEqual(JSON.parse(read), [0.5, 0.25, 0.75], 'and what the robot published came back');
  assert.equal(calls.at(-1), 'hold');
  const stats = robot.edgeStats('arm');
  assert.ok(stats.accepted > 0 && stats.lateMaxMs >= 0);
  assert.ok(Object.values(stats.rejected).every((n) => n > 0));
});

test('a robot closed while a command stands is braked before it leaves', async (t) => {
  const session = `127.0.0.1:${await freePort()}`;
  const robot = await Robot.connect('arm7', { arm: ARM, gripper: PARTS.gripper }, { session });
  await robot.arm();
  const python = spawn('uv', ['run', '--no-sync', 'python', join(REPO, 'javascript/tests/native/drive.py'), session, 'forever'], { cwd: REPO, stdio: 'ignore' });
  t.after(() => python.kill());
  const calls = [];
  const loop = robot.control({ arm: { command: () => calls.push('go'), safe: (b) => calls.push(b) }, gripper: { command: () => {}, safe: () => {} } }, { tick: () => (robot.publish('arm', { pos: [0, 0], vel: [0, 0] }), robot.publish('gripper', 1)) });
  await until('a command', () => calls.length > 5);
  await robot.close();
  assert.equal(calls.at(-1), 'hold');
  await loop;
  assert.equal(calls.filter((c) => c === 'hold').length, 1);
});

test('closing a robot from its own tick ends the loop without an error', async () => {
  await using host = await Host.open();
  const robot = await Robot.connect('arm7', { arm: ARM }, { session: host });
  const tick = async () => {
    await robot.close();
    robot.publish('arm', { pos: [0, 0], vel: [0, 0] });
    return robot.mode;
  };
  await robot.control({ arm: { command: () => {}, safe: () => {} } }, { tick });
});

test('publish checks fields and sizes, and refuses what a session cannot take', async () => {
  await using host = await Host.open();
  await using robot = await Robot.connect('arm7', PARTS, { session: host });
  robot.publish('arm', { pos: [0, 0], vel: new Float64Array(2) });
  robot.publish('task', 'wave');
  assert.throws(() => robot.publish('elbow', 1), /arm7 has no part 'elbow' \(its parts: .*arm/);
  assert.throws(() => robot.publish('arm', { pos: [0, 0] }), /arm needs vel/);
  assert.throws(() => robot.publish('arm', [0, 0]), /arm has fields pos, vel/);
  assert.throws(() => robot.publish('gripper', [1, 2]), /2 elements, the part declares 1/);
  assert.throws(() => robot.publish('task', 3), /task\.text is utf8/);
  assert.throws(() => robot.publishJpeg('cam', Buffer.from('not one')), /not a JPEG/);
  await assert.rejects(Robot.connect('b', { arm: { ...ARM, safe: undefined } }, { session: host }), (e) => e instanceof RangeError && /safe behaviour/.test(e.message));
  await robot.close();
  robot.publish('arm', { pos: [0, 0], vel: [0, 0] });
  assert.throws(() => robot.mode, { code: 'CLOSED' });
});

test('an e-stop latches at once, and a robot that stopped on its own waits for rearm', async () => {
  await using host = await Host.open();
  await using robot = await Robot.connect('arm7', PARTS, { session: host });
  await assert.rejects(robot.rearm('nobody'), (e) => e instanceof SessionError && typeof e.code === 'string');
  await robot.arm();
  assert.equal(robot.mode, 'armed');
  robot.estop('button');
  await until('the e-stop at the host', () => robot.mode === 'estop' && robot.modeReason === 'estop_local');
  await robot.clearEstop();
  await until('the clear', () => robot.modeReason === 'estop_cleared');
  await robot.disarm();
  await robot.arm();
  robot.reportSafe('watchdog');
  await robot.rearm();
  await assert.rejects(robot.keep('a test'), { code: 'UNSUPPORTED' }, 'this host records nothing');
  assert.equal(robot.mode, 'armed');
});

test('a clear answers for the host, and an e-stop after it stands', async (t) => {
  const host = await Host.open();
  const robot = await Robot.connect('arm7', PARTS, { session: host });
  t.after(() => robot.close().catch(() => {}));
  robot.estop('button');
  await until('the e-stop at the host', () => robot.modeReason === 'estop_local');
  const cleared = robot.clearEstop();
  robot.estop('again');
  await cleared;
  await until('the second e-stop at the host', () => robot.modeReason === 'estop_local');
  await host.close();
  await assert.rejects(robot.clearEstop(), { code: 'TIMEOUT' });
});

test('a session is hosted here when nothing else hosts it, by a robot or a recorder', async () => {
  const file = join(dir, 'local.mcap');
  const recorder = await SessionRecorder.start(file);
  assert.equal(await listening(PORT), true);
  const robot = await Robot.connect('arm7', PARTS);
  assert.ok(robot.address.startsWith(`127.0.0.1:${PORT}#`) && robot.address.endsWith('/arm7'));
  for (let i = 0; i < 10; i++) {
    robot.publish('task', `take ${i}`);
    await sleep(5);
  }
  await robot.close();
  assert.equal(await listening(PORT), true, 'the recorder hosts it');
  const stats = await recorder.close();
  assert.ok(stats.messages > 0);
  assert.equal(await recorder.close(), stats);
  assert.equal(await listening(PORT), false);
  assert.equal(readFileSync(file).subarray(1, 5).toString(), 'MCAP');
  assert.ok(statSync(file).size > 0);
});

test('a host lives until it is closed, though nothing mentions it', async (t) => {
  const program = `const { Host } = await import(${JSON.stringify(DIST)});
    const start = async () => (await Host.open()).address;
    const port = /:(\\d+)/.exec(await start())[1];
    for (let i = 0; i < 20; i++) { gc(); await new Promise((r) => setTimeout(r, 10)); }
    console.log(port);
    setInterval(() => {}, 1000);`;
  const child = spawn(process.execPath, ['--expose-gc', '--input-type=module', '-e', program], { stdio: ['ignore', 'pipe', 'inherit'] });
  t.after(() => child.kill());
  const port = Number(await new Promise((resolve) => child.stdout.once('data', resolve)));
  assert.equal(await listening(port), true);
});

test("a session's key is in the address, never in what inspecting shows", async () => {
  await using host = await Host.open();
  await using robot = await Robot.connect('arm7', PARTS, { session: host });
  const key = host.address.split('#')[1];
  assert.ok(key.length > 52);
  for (const shown of [inspect(host), inspect(robot), String(host)]) assert.ok(!shown.includes(key), shown);
});

test('an addon of another version is refused, naming both', () => {
  const stale = join(dir, 'stale.cjs');
  writeFileSync(stale, "module.exports = { version: () => '0.0.1' };");
  const program = `const { Host } = await import(${JSON.stringify(DIST)}); await Host.open().catch((e) => console.log(e.code, e.message));`;
  const { stdout } = spawnSync(process.execPath, ['--input-type=module', '-e', program], { env: { ...process.env, RLMESH_NATIVE: stale }, encoding: 'utf8' });
  assert.match(stdout, /^ADDON the native addon \(.*stale\.cjs\) is version 0\.0\.1, but this rlmesh is \d/);
});
