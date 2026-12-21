// Values on their way to the addon, in a runtime with no Float16Array (Node 22 to 23): a wrapper addon
// hands back the bytes each call was given. Needs dist/node.js and the addon (`mise run test:javascript:native`).
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, test } from 'node:test';

const FIELDS = { half: 'float16', level: 'int8', count: 'int64', total: 'uint64', on: 'bool', mask: 'uint8' };
const dir = mkdtempSync(join(tmpdir(), 'rlmesh-arrays-'));
after(() => rmSync(dir, { recursive: true, force: true }));
const addon = process.env.RLMESH_NATIVE ?? new URL(`../../dist/rlmesh.${process.platform}-${process.arch}.node`, import.meta.url).pathname;
const wrapper = join(dir, 'wrapper.cjs');
writeFileSync(
  wrapper,
  `const addon = require(${JSON.stringify(addon)});
const parts = Object.entries(${JSON.stringify(FIELDS)}).map(([path, dtype]) => ({ path, kind: 'x/' + path, fields: [{ name: 'value', dtype, shape: [2] }] }));
const seen = (globalThis.seen = []);
module.exports = {
  ...addon,
  connectRobot: async () => ({ parts: () => parts, publish: (path, [bytes]) => (seen.push(Buffer.from(bytes)), 1) }),
  bindController: async () => ({ publishedParts: () => [], send: ([{ tensor }]) => (seen.push(Buffer.from(tensor.data)), []) }),
};
`,
);
process.env.RLMESH_NATIVE = wrapper;
delete globalThis.Float16Array;
const { Controller, Robot } = await import('../../dist/node.js');
const robot = await Robot.connect('r', {});
const controller = await new Controller({}, { session: '' }).bind('r');

const published = (path, value) => (robot.publish(path, value), globalThis.seen.pop());
const sent = (action) => (controller.send({ a: action }, { native: null }), globalThis.seen.pop());
const u16 = (bytes) => [bytes.readUInt16LE(0), bytes.readUInt16LE(2)];

test('float16 fields take numbers, rounded to even, and the raw bits a read gives', () => {
  assert.deepEqual(u16(published('half', [1.5, 1 + 2 ** -11])), [0x3e00, 0x3c00]);
  assert.deepEqual(u16(published('half', Float32Array.of(-2, 0.5))), [0xc000, 0x3800]);
  assert.deepEqual(u16(published('half', Uint16Array.of(0x3e00, 0x3c00))), [0x3e00, 0x3c00]);
  assert.deepEqual(u16(sent({ data: [1.5, -2], shape: [2], dtype: 'float16' })), [0x3e00, 0xc000]);
});

test('64-bit integers keep every digit when their dtype changes', () => {
  const big = 2n ** 53n + 1n;
  const bytes = published('count', BigUint64Array.of(big, 7n));
  assert.deepEqual([bytes.readBigInt64LE(0), bytes.readBigInt64LE(8)], [big, 7n]);
  const actions = sent({ data: BigUint64Array.of(big, 7n), shape: [2], dtype: 'int64' });
  assert.deepEqual([actions.readBigInt64LE(0), actions.readBigInt64LE(8)], [big, 7n]);
});

test('a plain number an integer field cannot hold is refused', () => {
  assert.deepEqual([...published('level', [-128, 127])], [0x80, 0x7f]);
  assert.throws(() => published('level', [0, 300]), (e) => e instanceof RangeError && e.message === 'level.value: 300 does not fit int8');
  assert.throws(() => published('mask', [-1, 0]), RangeError);
  assert.throws(() => published('total', [-1, 0]), RangeError);
});

test('a float action is never truncated into an integer dtype', () => {
  assert.throws(() => sent({ data: Float64Array.of(1.7, 2), shape: [2], dtype: 'int32' }), (e) => e instanceof TypeError && e.message === 'a: cannot send float64 as int32');
  assert.throws(() => sent({ data: [1.7, 2], shape: [2], dtype: 'int32' }), TypeError);
  assert.equal(sent({ data: [1, 2], shape: [2], dtype: 'int32' }).readInt32LE(4), 2);
});

test('a Uint8Array fills a bool field, as a read returns one', () => {
  assert.deepEqual([...published('on', Uint8Array.of(1, 0))], [1, 0]);
  assert.deepEqual([...published('on', [true, false])], [1, 0]);
  assert.deepEqual([...sent({ data: Uint8Array.of(1, 0), shape: [2], dtype: 'bool' })], [1, 0]);
});
