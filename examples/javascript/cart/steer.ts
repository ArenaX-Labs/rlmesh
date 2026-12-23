// The same model by role: it reads a joint and a target, wherever they are, and answers eight actions at a time.
import { defineModel } from "rlmesh";

export const steer = defineModel({
  spec: {
    input: {
      joint: { role: "proprio/joint_pos", dim: 1 },
      target: { role: "x/target_pos", dim: 1 },
    },
    output: { role: "action/joint_vel", dim: 1, range: [-1, 1] },
  },

  chunk: 8,
  predict({ joint, target }) {
    let distance = target[0] - joint[0];
    return Array.from({ length: 8 }, () => {
      const push = Math.max(-1, Math.min(1, distance));
      distance -= push * 0.15; // How far the cart goes in one step at full speed.
      return [push];
    });
  },
});
