// Without a flag, the unit tests; --e2e, --native and --demo run the suite in that folder.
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
