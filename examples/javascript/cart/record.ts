// Records the cart's path to a file, and gives up on an episode that takes too long.
import { createWriteStream } from "node:fs";
import { run } from "rlmesh";
import { steer } from "./steer.ts";

const path = createWriteStream("path.csv");
path.write("episode,step,position\n");

const result = await run(steer, "127.0.0.1:5555/cart", {
  episodes: 10,
  hooks: {
    onStep({ episode, step, read, endEpisode }) {
      const [position] = read("proprio/joint_pos");
      path.write(`${episode},${step},${position}\n`);
      if (step === 24) endEpisode("too slow");
    },
    onEpisodeEnd(episode) {
      console.log(`episode ${episode.index}: ${episode.endReason ?? "reached the flag"}`);
    },
  },
});

path.end();
console.log(`${result.totalSteps} positions in path.csv`);
