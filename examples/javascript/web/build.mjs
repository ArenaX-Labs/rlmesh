// Bundles the three pages into dist/, with the worker and the wasm that rlmesh runs beside them.
import { cpSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import * as esbuild from "esbuild";

const here = import.meta.dirname;
const rlmesh = join(dirname(createRequire(import.meta.url).resolve("rlmesh/package.json")), "dist");
const pages = ["watch", "teleop", "react"];

rmSync(join(here, "dist"), { recursive: true, force: true });
await esbuild.build({
  absWorkingDir: here,
  entryPoints: pages.map((page) => ({
    in: page === "react" ? "react/main.tsx" : `${page}/main.ts`,
    out: `${page}/main`,
  })),
  outdir: "dist",
  bundle: true,
  splitting: true, // What the pages share, such as rlmesh, is one file beside worker.js.
  minify: true,
  format: "esm",
  target: "es2024",
  jsx: "automatic",
});
for (const page of pages)
  cpSync(join(here, page, "index.html"), join(here, "dist", page, "index.html"));
cpSync(join(here, "style.css"), join(here, "dist/style.css"));
for (const file of ["worker.js", "rlmesh_bg.wasm"])
  cpSync(join(rlmesh, file), join(here, "dist", file));
