// Runs the model four of its actions at a time, and prints how each episode went.
import { run } from "rlmesh";
import { steer } from "./steer.ts";

const result = await run(steer, "127.0.0.1:5555/cart", {
  seeds: [1, 2, 3],
  clock: { replanEvery: 4 },
});

console.table(result.episodes, ["seed", "steps", "reward", "success"]);
console.log(`${result.meanReward.toFixed(1)} reward an episode, on ${result.clock}`);
