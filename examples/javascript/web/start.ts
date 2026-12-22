// Starts the whole demo: a session, the arm's program, and the gateway that serves the pages. Ctrl-C ends all three.
import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { join } from "node:path";
import { hostSession } from "rlmesh";

const HERE = import.meta.dirname;
const GATEWAY = process.env.RLMESH_GATEWAY ?? join(HERE, "../../../target/release/rlmesh-gateway");
const PORT = process.env.PORT ?? "18080";
const token = randomBytes(24).toString("hex");

await using session = await hostSession();

const robot = start(process.execPath, [join(HERE, "../desk-arm/robot.ts")], {
  DESK_ARM_SESSION: session.address,
});
const gateway = start(
  GATEWAY,
  ["--port", PORT, "--max-priority", "operator", "--static", join(HERE, "dist")],
  {
    RLMESH_GATEWAY_ADDRESS: session.address,
    RLMESH_GATEWAY_TOKEN: token,
  },
);

console.log(`Watch: http://127.0.0.1:${PORT}/watch/#t=${token}`);
console.log(`Drive: http://127.0.0.1:${PORT}/teleop/#t=${token}`);
console.log(`React: http://127.0.0.1:${PORT}/react/#t=${token}`);
await Promise.race([robot, gateway]);

/** Runs a program next to this one, and settles when it ends. */
function start(program: string, args: string[], env: Record<string, string>): Promise<void> {
  const child = spawn(program, args, { stdio: "inherit", env: { ...process.env, ...env } });
  process.once("exit", () => child.kill());
  return new Promise((resolve, reject) => {
    child.once("error", reject);
    child.once("exit", () => resolve());
  });
}
