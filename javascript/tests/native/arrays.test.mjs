// Values on their way to the addon, in a runtime with no Float16Array (Node 22 to 23): a wrapper addon
// hands back the bytes each call was given.
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";

const FIELDS = { half: "float16", level: "int8", count: "int64", total: "uint64", on: "bool" };
const dir = mkdtempSync(join(tmpdir(), "rlmesh-arrays-"));
after(() => rmSync(dir, { recursive: true, force: true }));
const addon =
  process.env.RLMESH_NATIVE ??
  new URL(`../../dist/rlmesh.${process.platform}-${process.arch}.node`, import.meta.url).pathname;
const seen = (globalThis.seen = []);
process.env.RLMESH_NATIVE = join(dir, "wrapper.cjs");
writeFileSync(
  process.env.RLMESH_NATIVE,
  `const fields = Object.fromEntries(Object.entries(${JSON.stringify(FIELDS)}).map(([path, dtype]) => [path, [{ name: 'value', dtype, elements: 2 }]]));
module.exports = { ...require(${JSON.stringify(addon)}), connectRobot: async () => ({ fields, publish: (path, [bytes]) => globalThis.seen.push(Buffer.from(bytes)) }) };`,
);
delete globalThis.Float16Array;
const { connectRobot } = await import("../../dist/node.js");
const robot = await connectRobot({ name: "r", parts: {} });
const published = (path, value) => (robot.publish(path, value), seen.pop());
const u16 = (bytes) => [bytes.readUInt16LE(0), bytes.readUInt16LE(2)];

test("float16 fields take numbers, rounded to even, and the raw bits a read gives", () => {
  assert.deepEqual(u16(published("half", [1.5, 1 + 2 ** -11])), [0x3e00, 0x3c00]);
  assert.deepEqual(u16(published("half", Float32Array.of(-2, 0.5))), [0xc000, 0x3800]);
  assert.deepEqual(u16(published("half", Uint16Array.of(0x3e00, 0x3c00))), [0x3e00, 0x3c00]);
});

test("an integer field takes what it can hold, exactly, and refuses the rest", () => {
  const big = 2n ** 53n + 1n;
  const bytes = published("count", BigUint64Array.of(big, 7n));
  assert.deepEqual([bytes.readBigInt64LE(0), bytes.readBigInt64LE(8)], [big, 7n]);
  assert.deepEqual([...published("level", [-128, 127])], [0x80, 0x7f]);
  assert.deepEqual([...published("on", [true, false])], [1, 0]);
  for (const [path, value, says] of [
    ["level", [0, 300], "[1] is 300, which does not fit int8"],
    ["level", [0, 1.5], "[1] is 1.5, not a whole number"],
    ["total", [-1, 0], "[0] is -1, which does not fit uint64"],
    ["count", [Number.NaN, 0], "[0] is NaN, not a whole number"],
  ]) {
    assert.throws(
      () => published(path, value),
      (e) => e instanceof RangeError && e.message === `${path}.value${says}`,
    );
  }
});
