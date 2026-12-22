// Runs a model on the cart for three seeded episodes, and prints how each one went.
import { defineModel, run, spaces } from "rlmesh";

const steerCart = defineModel({
  observationSpace: { position: spaces.box(-3, 3, [1]), flag: spaces.box(-3, 3, [1]) },
  actionSpace: spaces.box(-1, 1, [1]),

  predict({ position, flag }) {
    return [Math.max(-1, Math.min(1, flag[0] - position[0]))];
  },
});

const result = await run(steerCart, "127.0.0.1:5555/cart", { seeds: [1, 2, 3] });

console.table(result.episodes, ["seed", "steps", "reward", "success"]);
console.log(`${result.meanReward.toFixed(1)} reward an episode`);
