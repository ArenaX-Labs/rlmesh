// The arm's own program: publishes what it senses and plays the commands that reach it, until Ctrl-C.
import { connectRobot } from "rlmesh";
import { deskArm } from "./desk-arm.ts";
import { SimulatedArm } from "./simulated-arm.ts";

const hardware = new SimulatedArm();

await using robot = await connectRobot(deskArm, { session: process.env.DESK_ARM_SESSION });
await robot.arm(); // Nothing real moves. With a real arm, leave this to the person who watches it.
console.log(`the arm is at ${robot.address}`);

await robot.control({
  camera: { read: () => hardware.photograph() },
  joints: {
    read: () => ({ pos: hardware.angles() }),
    command: (target) => hardware.moveTo(target),
    safe: () => hardware.hold(),
  },
  gripper: {
    read: () => hardware.opening,
    command: (opening) => hardware.setOpening(opening),
    safe: () => {}, // It keeps its opening.
  },
});
