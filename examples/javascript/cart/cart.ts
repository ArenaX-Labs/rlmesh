// A cart on a track that has to stop at a flag. A camera watches it.
import { defineEnv, spaces } from "rlmesh";
import { drawTrack } from "./draw.ts";

const TICK = 1 / 20; // seconds

export const cart = defineEnv({
  observationSpace: {
    camera: spaces.box(0, 255, [64, 128, 3], { dtype: "uint8", role: "image/primary" }),
    position: spaces.box(-3, 3, [1], { role: "proprio/joint_pos" }),
    velocity: spaces.box(-9, 9, [1], { role: "proprio/joint_vel" }),
    flag: spaces.box(-3, 3, [1], { role: "x/target_pos" }),
  },
  actionSpace: spaces.box(-1, 1, [1], { role: "action/joint_vel" }),
  tickHz: 20,

  make() {
    let position = 0;
    let velocity = 0;
    let flag = 0;
    let steps = 0;

    const observe = () => ({
      camera: drawTrack({ position, flag }),
      position: [position],
      velocity: [velocity],
      flag: [flag],
    });

    return {
      reset({ random }) {
        [position, velocity, flag, steps] = [0, 0, random() * 4 - 2, 0];
        return { observation: observe() };
      },

      step(action) {
        velocity += (3 * action[0] - velocity) * 0.5;
        position = Math.max(-3, Math.min(3, position + velocity * TICK));
        steps += 1;

        const distance = Math.abs(flag - position);
        const success = distance < 0.05 && Math.abs(velocity) < 0.1;
        return {
          observation: observe(),
          reward: -distance,
          terminated: success,
          truncated: steps === 200,
          info: { success },
        };
      },
    };
  },
});
