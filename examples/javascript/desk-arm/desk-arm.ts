// What the arm is: read by the robot's own program and by the pages that show it.
import { defineRobot } from "rlmesh";

export const deskArm = defineRobot({
  name: "desk-arm",
  parts: {
    camera: { kind: "camera", width: 480, height: 360, hz: 20, encoding: "jpeg" },
    joints: {
      kind: "joints",
      names: ["base", "shoulder", "elbow", "wrist"],
      fields: ["pos"],
      hz: 100,
      command: "position",
      safe: "hold",
      limits: { pos: [-1.5, 1.5] },
    },
    gripper: { kind: "gripper", hz: 100, command: "position", safe: "hold" },
  },
});
