import {
  addon,
  callNativeAsync,
  type NativeHooks,
  type NativeRunOptions,
  type NativeStep,
} from "./addon.js";
import { type MaybePromise, toNativeCallback } from "./callbacks.js";
import { type Env, nativeEnv } from "./env.js";
import { type Model, nativeModel } from "./model.js";
import { interruptedError, openHandles } from "./open-handles.js";
import type { ImageRole, StateRole, TextRole } from "./roles.js";
import { actionForm } from "./tags.js";

/** Ticks, or a time, which needs the environment's `tickHz`. */
export type Span = number | `${number}ms` | `${number}s`;

type RoleValue<Role> = Role extends `image/${string}`
  ? { width: number; height: number; data: Uint8Array }
  : Role extends `text/${string}`
    ? string
    : Float32Array;

/** What a hook can end. */
interface Ending {
  /** End this episode here. It counts as truncated, and `reason` is its `endReason`. */
  endEpisode(reason?: string): void;
  /** End the run here. It resolves with what it has. */
  stopRun(reason?: string): void;
}

export interface EpisodeStart extends Ending {
  /** Its place in the run, from 0. */
  readonly index: number;
  readonly seed?: number;
}

/** One step of a run. */
export interface Step<O = unknown, A = unknown> extends Ending {
  /** The episode's place in the run, from 0. */
  readonly episode: number;
  readonly seed?: number;
  /** Which step of the episode this is, from 0. */
  readonly step: number;
  /** What the action was chosen from. */
  readonly observation: O;
  /** The action as the environment got it. */
  readonly action: A;
  readonly reward: number;
  readonly terminated: boolean;
  readonly truncated: boolean;
  readonly info: Readonly<Record<string, unknown>>;
  /** What the observation holds under `role`, in an environment whose spaces say what they mean. */
  read<const R extends ImageRole | StateRole | TextRole>(role: R): RoleValue<R>;
}

export interface EpisodeResult {
  /** Its place in the run, from 0. That is also the place of its seed in `seeds`. */
  readonly index: number;
  readonly seed?: number;
  readonly steps: number;
  readonly reward: number;
  readonly terminated: boolean;
  readonly truncated: boolean;
  /** What the environment said of the episode in its last step's `info.success`. None when it said nothing. */
  readonly success?: boolean;
  readonly durationMs: number;
  /** The model's time per step, on average. */
  readonly predictMs?: number;
  /** The environment's time per step, on average. */
  readonly stepMs?: number;
  /** Why a hook ended it. */
  readonly endReason?: string;
}

export interface RunResult {
  /** In the order of their `index`. */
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
  onEpisodeStart?(episode: EpisodeStart): MaybePromise<void>;
  onStep?(step: Step<O, A>): MaybePromise<void>;
  onEpisodeEnd?(episode: EpisodeResult): MaybePromise<void>;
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
export async function run<O, A>(
  model: Model<O, A> | string,
  env: Env<any, any> | string,
  options: RunOptions<O, A> = {},
): Promise<RunResult> {
  const { signal, hooks } = options;
  checkOptions(model, options);
  signal?.throwIfAborted();

  // The first error of the program's own code, to throw as it was.
  let thrown: { error: unknown } | undefined;
  const onError = (error: unknown) => {
    thrown ??= { error };
  };
  const stop = new (addon().NativeStop)();
  const running = openRun(() => stop.stop());
  signal?.addEventListener("abort", stopRun);
  function stopRun() {
    stop.stop();
  }
  try {
    const nativeModelOrAddress = typeof model === "string" ? model : nativeModel(model, onError);
    const nativeEnvOrAddress = typeof env === "string" ? env : await nativeEnv(env, 1, onError);
    const callbacks = hooks && nativeHooks(hooks, actionReader(model), onError);
    const result: RunResult & { episodes: EpisodeResult[] } = await callNativeAsync(() =>
      addon().runModel(
        nativeModelOrAddress,
        nativeEnvOrAddress,
        nativeOptions(options),
        callbacks,
        stop,
      ),
    );
    // Copies finish in any order.
    result.episodes.sort((a, b) => a.index - b.index);
    return result;
  } catch (error) {
    if (running.interrupted) throw interruptedError();
    if (signal?.aborted) throw signal.reason;
    throw thrown ? thrown.error : error;
  } finally {
    signal?.removeEventListener("abort", stopRun);
    running.ended();
  }
}

function checkOptions(
  model: Model | string,
  { episodes, seeds, clock }: RunOptions<any, any>,
): void {
  if (seeds && episodes !== undefined && seeds.length !== episodes) {
    throw new RangeError(
      `episodes is ${episodes}, and there are ${seeds.length} seeds: give one of the two, or one seed for each episode`,
    );
  }
  if (clock?.replanEvery !== undefined && typeof model !== "string" && !model.chunk) {
    throw new RangeError(
      "replanEvery is for a model that answers several actions: give it a chunk",
    );
  }
}

const nativeOptions = ({
  episodes,
  seeds,
  maxEpisodeSteps,
  instruction,
  clock,
}: RunOptions<any, any>): NativeRunOptions => ({
  episodes,
  seeds: seeds && [...seeds],
  maxEpisodeSteps,
  instruction,
  replanEvery: clock?.replanEvery?.toString(),
  latency: clock?.latency?.toString(),
});

/** Registers a run that Ctrl-C ends. Closing it waits for the run to say that it `ended`. */
function openRun(stop: () => void) {
  let ended = () => {};
  const over = new Promise<void>((resolve) => (ended = resolve));
  const handle = {
    interrupted: false,
    close() {
      handle.interrupted = true;
      stop();
      return over;
    },
    ended() {
      openHandles.delete(handle);
      ended();
    },
  };
  openHandles.add(handle);
  return handle;
}

/** How a hook sees the action, which travels as one array when its parts have roles. */
function actionReader(model: Model | string): (action: unknown) => unknown {
  const space = typeof model === "string" ? undefined : model.actionSpace;
  return space ? actionForm(space).toProgram : (action) => action;
}

function nativeHooks(
  hooks: RunHooks<any, any>,
  readAction: (action: unknown) => unknown,
  onError: (error: unknown) => void,
): NativeHooks {
  return {
    episodeStart:
      hooks.onEpisodeStart &&
      toNativeCallback(onError, async ({ index, seed }) => {
        const request = endRequest();
        await hooks.onEpisodeStart!({ index, seed, ...request.functions });
        return request.made;
      }),
    step:
      hooks.onStep &&
      toNativeCallback(onError, async (native) => {
        const request = endRequest();
        await hooks.onStep!(stepOf(native, readAction, request.functions));
        return request.made;
      }),
    episodeEnd:
      hooks.onEpisodeEnd && toNativeCallback(onError, (episode) => hooks.onEpisodeEnd!(episode)),
  };
}

/** The functions that let a hook end something, and what it `made` of them. */
function endRequest() {
  const made: { end?: "episode" | "run"; reason?: string } = {};
  const functions: Ending = {
    endEpisode(reason) {
      Object.assign(made, { end: "episode", reason });
    },
    stopRun(reason) {
      Object.assign(made, { end: "run", reason });
    },
  };
  return { made, functions };
}

/** A step as a hook sees it. Its arrays are copied out of the addon only when they are read. */
function stepOf(
  native: NativeStep,
  readAction: (action: unknown) => unknown,
  ending: Ending,
): Step<any, any> {
  const { episode, seed, step, reward, terminated, truncated } = native;
  return {
    episode,
    seed,
    step,
    reward,
    terminated,
    truncated,
    ...ending,
    get observation() {
      return native.observation;
    },
    get action() {
      return readAction(native.action);
    },
    get info() {
      return native.info;
    },
    read(role) {
      const { value, shape } = native.read(role);
      if (!role.startsWith("image/")) return value;
      const [height, width] = shape;
      return { height, width, data: value };
    },
  };
}
