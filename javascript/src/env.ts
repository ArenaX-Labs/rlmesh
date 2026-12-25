import type { NativeEnv } from "./addon.js";
import { type MaybePromise, toNativeCallback } from "./callbacks.js";
import { checkNames, checkPlain, checkPositive, checkType, refusal } from "./check.js";
import { unless, within } from "./races.js";
import { type Given, type Received, type Space, arrange, checkSpace, spaceJson } from "./spaces.js";
import { actionForm, tagsJson } from "./tags.js";

type Info = Record<string, unknown>;

/** How an episode starts. */
export interface ResetContext {
  seed: number;
  /** The next random number from 0 to 1. The seed decides them all, so an episode can be run again. */
  random(): number;
  /** What a run asks of this episode, where it does. */
  options: Readonly<Info>;
}

/** One copy of an environment. Its functions may be `async`. */
export interface EnvInstance<O, A> {
  reset(context: ResetContext): MaybePromise<{ observation: Given<O>; info?: Info }>;
  /**
   * Play one action. `terminated` ends the episode because it is over, and `truncated` because it took
   * too long. In the `info` of the last step, `success` says whether the episode went well: runs count it.
   */
  step(action: Received<A>): MaybePromise<{
    observation: Given<O>;
    reward?: number;
    terminated?: boolean;
    truncated?: boolean;
    info?: { success?: boolean } & Info;
  }>;
  /** Called once, when nothing will use this copy again. */
  close?(): MaybePromise<void>;
}

export interface Env<O extends Space = Space, A extends Space = Space> {
  readonly observationSpace: O;
  readonly actionSpace: A;
  /** Steps per second of the world it simulates. A run's clock can then take times, such as `'100ms'`. */
  readonly tickHz?: number;
  /** Makes one copy, with a state of its own. */
  make(): MaybePromise<EnvInstance<O, A>>;
}

/** Describe an environment. The spaces decide what `step` receives, and what it has to answer. */
export function defineEnv<const O extends Space, const A extends Space>(env: Env<O, A>): Env<O, A> {
  describeEnv(env);
  return env;
}

function describeEnv({ observationSpace, actionSpace, tickHz, make }: Env<any, any>) {
  checkSpace("observationSpace", observationSpace);
  checkSpace("actionSpace", actionSpace);
  if (tickHz !== undefined) checkPositive("tickHz", tickHz);
  checkType("make", make, "function");
  const action = actionForm(actionSpace);
  const json = {
    observationSpace: JSON.stringify(spaceJson(observationSpace)),
    actionSpace: JSON.stringify(action.json),
    tags: tagsJson(observationSpace, action),
    tickHz,
  };
  return { action, json };
}

const STEP_NAMES = ["observation", "reward", "terminated", "truncated", "info"];

export const randomSeed = () => Math.floor(Math.random() * 2 ** 31);

/** Numbers from 0 to 1 that `seed` decides (sfc32). */
function randomFrom(seed: number): () => number {
  let [a, b, c, d] = [seed | 0, Math.floor(seed / 2 ** 32) | 0, 0x9e3779b9 | 0, 1];
  const next = () => {
    const sum = (((a + b) | 0) + d) | 0;
    d = (d + 1) | 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) | 0;
    c = (((c << 21) | (c >>> 11)) + sum) | 0;
    return (sum >>> 0) / 2 ** 32;
  };
  // The first numbers of close seeds are alike.
  for (let i = 0; i < 12; i++) next();
  return next;
}

/** How long an environment's own `close` may take. */
const CLOSE_MS = 5000;

/** Copies of an environment, open until `close`, which the addon may call before for each. */
export interface OpenEnv {
  native: NativeEnv;
  close(): Promise<unknown>;
}

/** Closes a copy. What goes wrong then is shown, and takes no result with it. */
async function closeCopy(copy: EnvInstance<any, any>): Promise<void> {
  const late = new Error(`an environment's close has not returned after ${CLOSE_MS / 1000} s`);
  await within(CLOSE_MS, (async () => copy?.close?.())(), late).catch(console.error);
}

/** A call that names one copy, and waited for this thread while the server was told to stop. */
const LATE = { observation: null, info: {}, late: true } as const;

/**
 * Makes `copies` of the environment, unless `stop` aborts. `onError` gets what its functions throw, and
 * `toldToStop` says whether their server was told to stop.
 */
export async function openEnv(
  env: Env<any, any>,
  copies: number,
  stop: AbortSignal,
  onError: (error: unknown) => void,
  toldToStop = () => false,
): Promise<OpenEnv> {
  const { action, json } = describeEnv(env);
  const instances: EnvInstance<any, any>[] = [];
  const making = Array.from({ length: copies }, async (_, copy) => {
    instances[copy] = await env.make();
  });
  const closing: Promise<void>[] = [];
  const closeOne = (copy: number) =>
    (closing[copy] ??= making[copy]!.then(
      () => closeCopy(instances[copy]!),
      () => {},
    ));
  const close = () => Promise.all(making.map((_, copy) => closeOne(copy)));
  try {
    await unless(stop, Promise.all(making));
    for (const copy of instances) {
      checkType("the reset of a copy", copy?.reset, "function");
      checkType("the step of a copy", copy.step, "function");
    }
  } catch (error) {
    // Those that are still being made close once they are.
    void close();
    await Promise.all(instances.map((_, copy) => closeOne(copy)));
    throw error;
  }

  const arranged = <T extends { observation: unknown; info?: Info }>(answer: T) => {
    const { observation, info = {} } = answer;
    if (typeof info !== "object" || Array.isArray(info)) throw refusal("info", info, "an object");
    checkPlain("info", info);
    return {
      ...answer,
      info,
      observation: arrange(env.observationSpace, observation, "observation"),
    };
  };
  const native: NativeEnv = {
    copies,
    ...json,
    reset: toNativeCallback(onError, async ({ copy, seed = randomSeed(), options, alone }) => {
      if (alone && toldToStop()) return LATE;
      const answer = await instances[copy]!.reset({ seed, random: randomFrom(seed), options });
      checkNames("the answer of reset", answer, ["observation", "info"]);
      return arranged(answer);
    }),
    step: toNativeCallback(onError, async (call) => {
      if (call.alone && toldToStop()) return LATE;
      const answer = await instances[call.copy]!.step(action.toProgram(call.action));
      checkNames("the answer of step", answer, STEP_NAMES);
      const { reward, terminated, truncated } = answer;
      if (reward !== undefined) checkType("reward", reward, "number");
      if (terminated !== undefined) checkType("terminated", terminated, "boolean");
      if (truncated !== undefined) checkType("truncated", truncated, "boolean");
      return arranged(answer);
    }),
    close: toNativeCallback(onError, closeOne),
  };
  return { native, close };
}
