import assert from "node:assert/strict";
import { test } from "node:test";
import { defineEnv, openEnv } from "../src/env.js";
import { spaces } from "../src/spaces.js";

test("a call that names one copy does not reach it once its server was told to stop", async () => {
  const calls: string[] = [];
  let stopped = false;
  const env = defineEnv({
    observationSpace: spaces.discrete(9),
    actionSpace: spaces.discrete(9),
    make: () => ({
      reset: () => (calls.push("reset"), { observation: 0 }),
      step: () => (calls.push("step"), { observation: 0 }),
    }),
  });
  const { native } = await openEnv(
    env,
    1,
    new AbortController().signal,
    assert.ifError,
    () => stopped,
  );
  const ask = async (alone: boolean) => {
    calls.length = 0;
    const answers = [
      await native.reset({ copy: 0, options: {}, alone }),
      await native.step({ copy: 0, action: 0, alone }),
    ];
    return [calls.join(), ...answers.map((answer) => "value" in answer && "late" in answer.value)];
  };

  assert.deepEqual(await ask(true), ["reset,step", false, false]);
  stopped = true;
  assert.deepEqual(await ask(true), ["", true, true]);
  assert.deepEqual(
    await ask(false),
    ["reset,step", false, false],
    "the lanes of one call go on together",
  );
});
