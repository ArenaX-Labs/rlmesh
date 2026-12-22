import type { NativeEnv } from "./addon.js";
import { type MaybePromise, toNativeCallback } from "./callbacks.js";
import { type Given, type Received, type Space, arrange, spaceJson } from "./spaces.js";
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
  step(
    action: Received<A>,
  ): MaybePromise<{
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
  return env;
}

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

/** `copies` of the environment as the addon takes them. `onError` gets what its functions throw. */
export async function nativeEnv(
  env: Env<any, any>,
  copies: number,
  onError: (error: unknown) => void,
): Promise<NativeEnv> {
  const { observationSpace, actionSpace, tickHz } = env;
  const action = actionForm(actionSpace);
  const instances = await Promise.all(Array.from({ length: copies }, () => env.make()));

  const arranged = <T extends { observation: unknown; info?: Info }>(answer: T) => {
    if (!answer) throw new TypeError("an environment answers { observation }");
    return {
      ...answer,
      info: answer.info ?? {},
      observation: arrange(observationSpace, answer.observation, "observation"),
    };
  };
  return {
    copies,
    observationSpace: JSON.stringify(spaceJson(observationSpace)),
    actionSpace: JSON.stringify(action.json),
    tags: tagsJson(observationSpace, action),
    tickHz,
    reset: toNativeCallback(
      onError,
      async ({ copy, seed = Math.floor(Math.random() * 2 ** 31), options }) =>
        arranged(await instances[copy]!.reset({ seed, random: randomFrom(seed), options })),
    ),
    step: toNativeCallback(onError, async (call) =>
      arranged(await instances[call.copy]!.step(action.toProgram(call.action))),
    ),
    close: toNativeCallback(onError, (copy) => instances[copy]!.close?.()),
  };
}
