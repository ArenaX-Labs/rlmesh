import {
  addon,
  callNative,
  callNativeAsync,
  type NativeHooks,
  type NativeRunOptions,
  type NativeStep,
} from "./addon.js";
import { advise } from "./advice.js";
import { type MaybePromise, toNativeCallback } from "./callbacks.js";
import { checkNames, checkType, checkWhole, refusal } from "./check.js";
import { type Env, openEnv, randomSeed } from "./env.js";
import { type Model, nativeModel } from "./model.js";
import { interruptible } from "./open-handles.js";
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
  readonly seed: number;
}

/** One step of a run. */
export interface Step<O = unknown, A = unknown> extends Ending {
  /** The episode's place in the run, from 0. */
  readonly episode: number;
  readonly seed: number;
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
  readonly seed: number;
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
  /** What to know about how the model fits the environment. Each is also printed, once. */
  readonly advisories: readonly Advisory[];
}

/** Something that a run went on with and that you may not want, such as a gripper that is always open. */
export interface Advisory {
  readonly severity: "info" | "caution";
  readonly message: string;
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
  /** Default: random ones, which the results name. */
  seeds?: readonly number[];
  maxEpisodeSteps?: number;
  /** What to tell a model that reads `text/instruction`, in place of the environment's words. */
  instruction?: string;
  clock?: {
    /** How many of the model's actions to play before asking it again, for one with a `chunk`. Default: 1. */
    replanEvery?: Span;
    /**
     * How late each answer is, as if the model took that long. The world waits for it either way.
     * A late chunk starts with the action meant for the step it starts on, so a `chunk` needs
     * `latency` more actions than `replanEvery`. A model without a `chunk` plays its action late.
     */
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
  checkRun(model, env, options);
  // The first error of the program's own code, to throw as it was.
  let thrown: { error: unknown } | undefined;
  const onError = (error: unknown) => {
    thrown ??= { error };
  };
  return interruptible(options.signal, async (stop) => {
    const opened = typeof env === "string" ? undefined : await openEnv(env, 1, stop, onError);
    try {
      stop.throwIfAborted();
      const native = new (addon().NativeStop)();
      stop.addEventListener("abort", () => native.stop());
      const { hooks } = options;
      const result: RunResult & { episodes: EpisodeResult[] } = await callNativeAsync(() =>
        addon().runModel(
          typeof model === "string" ? model : nativeModel(model, onError),
          opened?.native ?? (env as string),
          nativeOptions(options),
          hooks && nativeHooks(hooks, actionReader(model), onError),
          native,
        ),
      );
      // A model served elsewhere says these only here.
      for (const { message } of result.advisories) advise(message);
      // Copies finish in any order.
      result.episodes.sort((a, b) => a.index - b.index);
      if (!thrown) return result;
    } catch (error) {
      thrown ??= { error };
    } finally {
      await opened?.close();
    }
    throw thrown.error;
  });
}

const OPTIONS = ["episodes", "seeds", "maxEpisodeSteps", "instruction", "clock", "hooks", "signal"];
const HOOKS = ["onEpisodeStart", "onStep", "onEpisodeEnd"];

function checkRun(
  model: Model | string,
  env: Env<any, any> | string,
  options: RunOptions<any, any>,
): void {
  if (typeof model !== "string") checkType("the model's predict", model?.predict, "function");
  if (typeof env !== "string" && typeof env?.make !== "function")
    throw refusal("the second argument", env, "an environment, or the address of a server");
  checkNames("options", options, OPTIONS);
  const { episodes, seeds, maxEpisodeSteps, instruction, clock = {}, hooks = {} } = options;
  if (episodes !== undefined) checkWhole("episodes", episodes, 0);
  if (seeds !== undefined && !Array.isArray(seeds)) throw refusal("seeds", seeds, "a list");
  seeds?.forEach((seed, i) => checkWhole(`seeds[${i}]`, seed));
  if (maxEpisodeSteps !== undefined) checkWhole("maxEpisodeSteps", maxEpisodeSteps, 1);
  if (instruction !== undefined) checkType("instruction", instruction, "string");
  checkNames("clock", clock, ["replanEvery", "latency"]);
  checkNames("hooks", hooks, HOOKS);
  for (const [name, hook] of Object.entries(hooks))
    if (hook !== undefined) checkType(name, hook, "function");
  if (seeds && episodes !== undefined && seeds.length !== episodes) {
    throw new RangeError(
      `episodes is ${episodes}, and there are ${seeds.length} seeds: give one of the two, or one seed for each episode`,
    );
  }
  const { replanEvery, latency } = clock;
  const isTimed = typeof env === "string" || env.tickHz !== undefined;
  if (latency !== undefined) checkSpan("latency", latency, 0, isTimed);
  if (replanEvery === undefined) return;
  checkSpan("replanEvery", replanEvery, 1, isTimed);
  const chunk = typeof model === "string" ? Infinity : (model.chunk ?? 1);
  if (typeof replanEvery === "number" ? replanEvery > chunk : chunk === 1)
    throw new RangeError(
      `replanEvery is ${replanEvery}, and the model answers ${chunk} at a time, as its chunk says`,
    );
}

function checkSpan(what: string, span: Span, least: number, isTimed: boolean): void {
  if (typeof span === "number") return checkWhole(what, span, least);
  if (!/^\d+(\.\d+)?(ms|s)$/.test(span)) throw refusal(what, span, 'steps, or a time like "100ms"');
  if (!isTimed) throw new RangeError(`${what} is a time, which needs the environment's tickHz`);
}

const nativeOptions = ({
  episodes = 1,
  seeds = Array.from({ length: episodes }, randomSeed),
  maxEpisodeSteps,
  instruction,
  clock,
}: RunOptions<any, any>): NativeRunOptions => ({
  seeds: [...seeds],
  maxEpisodeSteps,
  instruction,
  replanEvery: clock?.replanEvery?.toString(),
  latency: clock?.latency?.toString(),
});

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
  /** Wraps a hook that may end something, and answers with what it asked for. */
  const ending = <N>(
    name: "onEpisodeStart" | "onStep",
    eventOf: (native: N, ending: Ending) => any,
  ) =>
    hooks[name] &&
    toNativeCallback(onError, async (native: N) => {
      const request = endRequest();
      await hooks[name]!(eventOf(native, request.functions));
      return request.made();
    });
  return {
    episodeStart: ending("onEpisodeStart", (native: object, ending) => ({ ...native, ...ending })),
    step: ending("onStep", (native: NativeStep, ending) => stepOf(native, readAction, ending)),
    episodeEnd:
      hooks.onEpisodeEnd && toNativeCallback(onError, (episode) => hooks.onEpisodeEnd!(episode)),
  };
}

/** The functions that let a hook end something, and what it `made` of them, after which they throw. */
function endRequest() {
  const asked: { end?: "episode" | "run"; reason?: string } = {};
  let over = false;
  const ask = (name: string, end: "episode" | "run") => (reason?: string) => {
    if (over)
      throw new Error(`${name} was called after its hook had returned, and does nothing then`);
    Object.assign(asked, { end, reason });
  };
  const functions = { endEpisode: ask("endEpisode", "episode"), stopRun: ask("stopRun", "run") };
  const made = () => {
    over = true;
    return asked;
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
      const { value, shape } = callNative(() => native.read(role));
      if (!role.startsWith("image/")) return value;
      const [height, width] = shape;
      return { height, width, data: value };
    },
  };
}
