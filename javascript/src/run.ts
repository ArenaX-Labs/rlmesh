import { addon, wait, type NativeStep } from './addon.js';
import { answering, type Failure, type Maybe } from './call.js';
import { type Env, nativeEnv } from './env.js';
import type { ImageRole, StateRole, TextRole } from './meaning.js';
import { type Model, nativeModel } from './model.js';
import { interruption, open } from './open.js';

/** Ticks, or a time, which needs the environment's `tickHz`. */
export type Span = number | `${number}ms` | `${number}s`;

type Read<Role> =
  Role extends `image/${string}` ? { width: number; height: number; data: Uint8Array }
  : Role extends `text/${string}` ? string
  : Float32Array;

/** One step of a run. */
export interface Step<O = unknown, A = unknown> {
  readonly episode: number;
  readonly seed?: number;
  readonly step: number;
  /** What the action was chosen from, and the action as the environment got it. */
  readonly observation: O;
  readonly action: A;
  readonly reward: number;
  readonly terminated: boolean;
  readonly truncated: boolean;
  readonly info: Readonly<Record<string, unknown>>;
  /** What the observation holds under `role`, in an environment whose spaces say what they mean. */
  read<const R extends ImageRole | StateRole | TextRole>(role: R): Read<R>;
  /** End this episode here. It counts as truncated, and `reason` is its `endReason`. */
  endEpisode(reason?: string): void;
  /** End the run here. It resolves with what it has. */
  stopRun(reason?: string): void;
}

export interface EpisodeResult {
  readonly index: number;
  readonly seed?: number;
  readonly steps: number;
  readonly reward: number;
  readonly terminated: boolean;
  readonly truncated: boolean;
  /** What the environment said of the episode in its last step's `info.success`. None when it said nothing. */
  readonly success?: boolean;
  readonly durationMs: number;
  /** The mean time of the model and of the environment, per step. */
  readonly predictMs?: number;
  readonly stepMs?: number;
  /** Why a hook ended it. */
  readonly endReason?: string;
}

export interface RunResult {
  readonly episodes: readonly EpisodeResult[];
  /** The mean of the episodes' rewards. */
  readonly meanReward: number;
  /** The share of episodes with `success`. None when no episode said. */
  readonly successRate?: number;
  readonly totalSteps: number;
  /** Why a hook stopped the run. */
  readonly stopReason?: string;
  /** What the run's clock came to, in words. */
  readonly clock: string;
}

/** Called as the run goes. The run waits for each one, and an error in one ends it. */
export interface RunHooks<O = unknown, A = unknown> {
  onEpisodeStart?(episode: { index: number; seed?: number; endEpisode(reason?: string): void; stopRun(reason?: string): void }): Maybe<void>;
  onStep?(step: Step<O, A>): Maybe<void>;
  onEpisodeEnd?(episode: EpisodeResult): Maybe<void>;
}

export interface RunOptions<O = unknown, A = unknown> {
  /** How many episodes. Default: one, or one for each seed. */
  episodes?: number;
  seeds?: readonly number[];
  maxEpisodeSteps?: number;
  /** What to tell a model that reads `text/instruction`, in place of the environment's words. */
  instruction?: string;
  clock?: {
    /** How many of the model's actions to play before asking it again, for one with a `chunk`. Default: 1. */
    replanEvery?: Span;
    /** How late each answer is, as if the model took that long. The world waits for it either way. */
    latency?: Span;
  };
  hooks?: RunHooks<O, A>;
  /** Ends the run, which then rejects with the signal's reason. */
  signal?: AbortSignal;
}

/**
 * Run a model against an environment, and resolve with how each episode went. Either may be one of this
 * program, or the address of a served one. The environment waits for the model at every step.
 */
export async function run<O, A>(model: Model<O, A> | string, env: Env<any, any> | string, options: RunOptions<O, A> = {}): Promise<RunResult> {
  const { hooks, signal, clock = {}, seeds, ...rest } = options;
  if (seeds && options.episodes !== undefined && seeds.length !== options.episodes) throw new RangeError(`episodes is ${options.episodes}, and there are ${seeds.length} seeds: give one of the two, or one seed for each episode`);
  signal?.throwIfAborted();
  const failure: Failure = {};
  const stop = new (addon().NativeStop)();
  let ended: () => void = () => {};
  const running = { interrupted: false, close: () => ((running.interrupted = true), stop.stop(), over) };
  const over = new Promise<void>((resolve) => (ended = resolve));
  const abort = () => stop.stop();
  open.add(running);
  signal?.addEventListener('abort', abort);
  try {
    const nativeOptions = { ...rest, seeds: seeds && [...seeds], replanEvery: clock.replanEvery?.toString(), latency: clock.latency?.toString() };
    const theirs = typeof env === 'string' ? env : await nativeEnv(env, 1, failure);
    const mine = typeof model === 'string' ? model : nativeModel(model, failure);
    return await wait(() => addon().runModel(mine, theirs, nativeOptions, hooks && nativeHooks(hooks, failure), stop));
  } catch (error) {
    if (running.interrupted) throw interruption();
    if (signal?.aborted) throw signal.reason;
    throw failure.thrown ? failure.thrown.error : error;
  } finally {
    signal?.removeEventListener('abort', abort);
    open.delete(running);
    ended();
  }
}

function nativeHooks(hooks: RunHooks<any, any>, failure: Failure) {
  /** Calls a hook with the two ways to end something, and answers what it chose. */
  const ending = <T>(hook: (told: T & { endEpisode(reason?: string): void; stopRun(reason?: string): void }) => Maybe<void>, tell: (native: any) => T) =>
    answering(failure, async (native) => {
      const asked: { end?: string; reason?: string } = {};
      const told = Object.assign(tell(native) as object, {
        endEpisode: (reason?: string) => void Object.assign(asked, { end: 'episode', reason }),
        stopRun: (reason?: string) => void Object.assign(asked, { end: 'run', reason }),
      });
      await hook(told as never);
      return asked;
    });
  return {
    episodeStart: hooks.onEpisodeStart && ending(hooks.onEpisodeStart.bind(hooks), (started: { index: number }) => started),
    step: hooks.onStep && ending(hooks.onStep.bind(hooks), stepOf),
    episodeEnd: hooks.onEpisodeEnd && answering(failure, hooks.onEpisodeEnd.bind(hooks)),
  };
}

/** A step as a hook sees it. Its arrays are copied out of the addon only when they are read. */
function stepOf(native: NativeStep) {
  const { episode, seed, step, reward, terminated, truncated } = native;
  return {
    episode, seed, step, reward, terminated, truncated,
    get observation() { return native.observation; },
    get action() { return native.action; },
    get info() { return native.info; },
    read(role: string) {
      const { value, shape } = native.read(role);
      return role.startsWith('image/') ? { height: shape[0], width: shape[1], data: value } : value;
    },
  };
}
