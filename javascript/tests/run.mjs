// Unit tests: bundle tests/*.test.ts with esbuild into .test-dist/, then `node --test`.
// --e2e: tests/e2e/*.test.mjs, the browser client over dist/node.js against a real gateway.
// --native: tests/native/*.test.mjs, everything Node does over dist/node.js and the native addon, and the examples.
// --demo: tests/demo/*.test.mjs, the web demo's pages in Firefox.
import * as esbuild from "esbuild";
import { spawnSync } from "node:child_process";
import { readdirSync, rmSync } from "node:fs";

process.chdir(new URL("..", import.meta.url).pathname);
let files;
const suite = ["--e2e", "--native", "--demo"].find((flag) => process.argv.includes(flag))?.slice(2);
if (suite) {
  files = readdirSync(`tests/${suite}`)
    .filter((f) => f.endsWith(".test.mjs"))
    .map((f) => `tests/${suite}/${f}`);
} else {
  rmSync(".test-dist", { recursive: true, force: true });
  const entryPoints = readdirSync("tests")
    .filter((f) => f.endsWith(".test.ts"))
    .map((f) => `tests/${f}`);
  await esbuild.build({
    absWorkingDir: process.cwd(),
    entryPoints,
    outdir: ".test-dist",
    bundle: true,
    format: "esm",
    platform: "node",
    target: "es2022",
    sourcemap: "inline",
    logLevel: "warning",
    define: { RLMESH_VERSION: '"test"' },
    outExtension: { ".js": ".mjs" },
  });
  files = entryPoints.map((f) => f.replace(/^tests\//, ".test-dist/").replace(/\.ts$/, ".mjs"));
}
const r = spawnSync(process.execPath, ["--test", "--test-reporter=spec", ...files], {
  stdio: "inherit",
});
process.exit(r.status ?? 1);
