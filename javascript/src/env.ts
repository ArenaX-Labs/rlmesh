import { answering, type Failure, type Maybe } from './call.js';
import type { NativeEnv } from './addon.js';
import { type Given, type Received, type Space, arrange, spaceJson, tagsJson } from './spaces.js';

type Info = Record<string, unknown>;

/** How an episode starts. */
export interface Start {
  seed: number;
  /** The next random number from 0 to 1. The seed decides them all, so an episode can be run again. */
  random(): number;
  /** What the run asks of this episode. Python's `reset(options=...)`. */
  options: Readonly<Info>;
}

/** One copy of an environment. Its functions may be `async`. */
export interface Copy<O, A> {
  reset(start: Start): Maybe<{ observation: Given<O>; info?: Info }>;
  /**
   * Play one action. `terminated` ends the episode because it is over, and `truncated` because it took
   * too long. In the `info` of the last step, `success` says whether the episode went well: runs count it.
   */
  step(action: Received<A>): Maybe<{ observation: Given<O>; reward?: number; terminated?: boolean; truncated?: boolean; info?: { success?: boolean } & Info }>;
  /** Called once, when nothing will use this copy again. */
  close?(): Maybe<void>;
}

export interface Env<O extends Space = Space, A extends Space = Space> {
  readonly observationSpace: O;
  readonly actionSpace: A;
  /** Steps per second of the world it simulates. A run's clock can then take times, such as `'100ms'`. */
  readonly tickHz?: number;
  /** Makes one copy, with a state of its own. */
  make(): Maybe<Copy<O, A>>;
}

/** Describe an environment. The spaces decide what `step` receives, and what it has to answer. */
export function defineEnv<const O extends Space, const A extends Space>(env: Env<O, A>): Env<O, A> {
  return env;
}

/** Numbers from 0 to 1 that `seed` decides (sfc32). */
function randomFrom(seed: number): () => number {
  let [a, b, c, d] = [seed | 0, Math.floor(seed / 2 ** 32) | 0, 0x9e3779b9 | 0, 1];
  const next = () => {
    const t = (((a + b) | 0) + d) | 0;
    d = (d + 1) | 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) | 0;
    c = (c << 21) | (c >>> 11);
    c = (c + t) | 0;
    return (t >>> 0) / 2 ** 32;
  };
  for (let i = 0; i < 12; i++) next();
  return next;
}

/** `copies` of the environment as the addon takes them. What its code throws is kept in `failure`. */
export async function nativeEnv(env: Env<any, any>, copies: number, failure: Failure): Promise<NativeEnv> {
  const made = await Promise.all(Array.from({ length: copies }, () => env.make()));
  const observed = <T extends { observation: unknown; info?: Info }>(next: T) => {
    if (!next) throw new TypeError('an environment answers { observation }');
    return { ...next, info: next.info ?? {}, observation: arrange(env.observationSpace, next.observation, 'observation') };
  };
  return {
    copies,
    observationSpace: spaceJson(env.observationSpace),
    actionSpace: spaceJson(env.actionSpace),
    tags: tagsJson(env.observationSpace, env.actionSpace),
    tickHz: env.tickHz,
    reset: answering(failure, async ({ copy, seed = Math.floor(Math.random() * 2 ** 31), options }) => observed(await made[copy]!.reset({ seed, random: randomFrom(seed), options }))),
    step: answering(failure, async ({ copy, action }) => observed(await made[copy]!.step(action))),
    close: answering(failure, (copy) => made[copy]!.close?.()),
  };
}
