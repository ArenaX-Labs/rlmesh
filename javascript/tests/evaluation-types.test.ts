// Environments, models and runs that must not compile, and some that must (`mise run typecheck:javascript`).
import { test } from "node:test";
import { defineEnv, defineModel, run, spaces } from "../src/node.js";

test("descriptions decide the types (checked by the compiler)", () => {});

export async function checked() {
  const S = {
    image: spaces.box(0, 255, [4, 4, 3], { dtype: "uint8" }),
    state: spaces.box(-1, 1, [2]),
    task: spaces.text(80),
  };
  defineEnv({
    observationSpace: S,
    actionSpace: spaces.discrete(2),
    make: () => ({
      reset: () => ({ observation: { image: new Uint8Array(48), state: [0, 0], task: "go" } }),
      step(action) {
        const n: number = action;
        return {
          observation: { image: new Uint8Array(48), state: Float32Array.of(n, 0), task: "go" },
        };
      },
    }),
  });
  defineEnv({
    observationSpace: S,
    actionSpace: spaces.discrete(2),
    make: () => ({
      // @ts-expect-error `task` is missing
      reset: () => ({ observation: { image: new Uint8Array(48), state: [0, 0] } }),
      // @ts-expect-error a uint8 image from floats
      step: () => ({ observation: { image: new Float32Array(48), state: [0, 0], task: "go" } }),
    }),
  });
  defineEnv({
    observationSpace: S,
    actionSpace: spaces.box(-1, 1, [2]),
    make: () => ({
      reset: async () => ({
        observation: { image: new Uint8Array(48), state: [0, 0], task: "go" },
      }),
      async step(action) {
        // @ts-expect-error the action has two numbers
        const third: number = action[2];
        return {
          observation: {
            image: new Uint8Array(48),
            state: [action[0], action[1] + third],
            task: "go",
          },
        };
      },
    }),
  });
  // @ts-expect-error a misspelt role
  spaces.box(-1, 1, [2], { role: "proprio/joint_poss" });
  // @ts-expect-error an image has no frame
  spaces.box(0, 255, [2, 2, 3], { dtype: "uint8", role: "image/primary", frame: "world" });
  // @ts-expect-error a rotation says how it is written
  spaces.box(-1, 1, [4], { role: "proprio/eef_rot" });
  // @ts-expect-error a sensor has no unit of command
  spaces.box(-1, 1, [4], { role: "proprio/joint_pos", unit: 0.05 });
  spaces.box(-1, 1, [4], { role: "proprio/eef_rot", encoding: "quat_xyzw" });
  spaces.box(-1, 1, [7], {
    parts: [
      { role: "action/delta_eef_pos", unit: 0.05 },
      { role: "action/delta_eef_rot", encoding: "axis_angle" },
      { role: "action/gripper", dim: 1, binary: true },
    ],
    clip: [-1, 1],
  });
  defineModel({
    observationSpace: S,
    actionSpace: spaces.discrete(2),
    predict: ({ state, task }) => (state[0] > 0 && task === "go" ? 1 : 0),
  });
  defineModel({
    observationSpace: S,
    actionSpace: spaces.discrete(2),
    // @ts-expect-error the environment has no such observation
    predict: ({ speed }) => (speed > 0 ? 1 : 0),
  });
  defineModel({
    observationSpace: S,
    actionSpace: spaces.discrete(2),
    // @ts-expect-error an array for a choice
    predict: () => [0, 1],
  });
  defineModel({
    observationSpace: S,
    actionSpace: spaces.box(-1, 1, [2]),
    chunk: 2,
    predict: ({ state }) => [state, [0, 0]],
  });
  defineModel({
    observationSpace: S,
    actionSpace: spaces.box(-1, 1, [2]),
    // @ts-expect-error a string for numbers
    predict({ state }) {
      return `${state[0]}`;
    },
  });
  const input = {
    eye: { role: "image/primary", height: 8, width: 8, dtype: "float32" },
    arm: [{ role: "proprio/eef_pos" }, { role: "proprio/gripper", dim: 1 }],
    task: { role: "text/instruction" },
  } as const;
  const output = { role: "action/delta_eef_pos" } as const;
  defineModel({
    spec: { input, output },
    predict({ eye, arm, task }) {
      const e: Float32Array = eye;
      const last: number = arm[3];
      const t: string = task;
      return [e.length, last, t.length];
    },
  });
  defineModel({
    spec: {
      input: {
        eye: { role: "image/primary", height: 8, width: 8 },
        arm: [{ role: "proprio/eef_pos" }, { role: "proprio/gripper", dim: 1 }],
        hand: { role: "proprio/eef_rot", encoding: "quat_xyzw" },
      },
      output,
    },
    predict({ eye, arm, hand }) {
      const e: Uint8Array = eye;
      const last: number = arm[3];
      return [e.length, last, hand[3]];
    },
  });
  // an action by names, in an environment and in a spec
  const named = {
    move: spaces.box(-1, 1, [2], { role: "action/joint_vel" }),
    grip: spaces.box(0, 1, [1], { role: "action/gripper" }),
  };
  defineEnv({
    observationSpace: S.state,
    actionSpace: named,
    make: () => ({
      reset: () => ({ observation: [0, 0] }),
      step: ({ move, grip }) => ({ observation: [move[1], grip[0]] }),
    }),
  });
  defineModel({
    spec: {
      input: { role: "proprio/joint_pos", dim: 2 },
      output: {
        move: { role: "action/joint_vel", dim: 2 },
        grip: { role: "action/gripper", dim: 1 },
      },
    },
    chunk: 2,
    predict: () => [
      { move: [0, 0], grip: [1] },
      { move: [0, 0], grip: [1] },
    ],
  });
  defineModel({
    spec: {
      input: { role: "proprio/joint_pos", dim: 2 },
      output: {
        move: { role: "action/joint_vel", dim: 2 },
        grip: { role: "action/gripper", dim: 1 },
      },
    },
    // @ts-expect-error a part is missing
    predict: () => ({ move: [0, 0] }),
  });
  // one input, not a dict
  defineModel({
    spec: { input: { role: "proprio/joint_pos", dim: 2 }, output },
    predict: (joints) => [joints[0], joints[1], 0],
  });
  defineModel({
    spec: { input, output },
    predict: ({ arm }): number[] => {
      // @ts-expect-error the state has four numbers
      const n: number = arm[4];
      return [n];
    },
  });
  // @ts-expect-error no predict
  defineModel({ spec: { input, output } });
  defineModel({
    spec: { input, output },
    chunk: 3,
    // @ts-expect-error a chunk is a list of actions
    predict: () => [1, 2, 3],
  });
  const good = defineModel({ spec: { input, output }, predict: async () => new Float32Array(3) });
  // @ts-expect-error a time needs its unit
  await run(good, "x", { clock: { latency: "100" } });
  await run(good, "x", {
    hooks: {
      onStep: (s) => {
        const { width, data } = s.read("image/primary");
        const j: Float32Array = s.read("proprio/joint_pos");
        const a: ArrayLike<number> = s.action;
        console.log(width, data, j, a);
      },
    },
  });
  const spacey = defineModel({
    observationSpace: S,
    actionSpace: spaces.box(-1, 1, [2]),
    predict: ({ state }) => state,
  });
  await run(spacey, "x", {
    hooks: {
      onStep: ({ observation, action }) =>
        console.log(observation.state[1].toFixed(), action[1].toFixed()),
    },
  });
}
