import type { NativeModel } from "./addon.js";
import { type MaybePromise, toNativeCallback } from "./callbacks.js";
import { type InputValue, type OutputValue, type Spec, joinOutput, specJson } from "./spec.js";
import { type Given, type Received, type Space, spaceJson } from "./spaces.js";
import { actionForm } from "./tags.js";

/** The episode that an observation is from. */
export interface Episode {
  readonly id: string;
  readonly seed?: number;
  /** How many times the model answered in this episode before: 0 at its start. */
  readonly asked: number;
}

/** A type parameter that a model did not give, since it has the other of a spec and spaces, is `never`. */
type IsMissing<T> = [T] extends [never] ? true : false;
type Observation<O, S> =
  IsMissing<S> extends true ? Received<O> : S extends Spec ? InputValue<S["input"]> : never;
type Action<A, S> =
  IsMissing<S> extends true ? Given<A> : S extends Spec ? OutputValue<S["output"]> : never;
type Answer<A, S, N> = IsMissing<N> extends true ? Action<A, S> : readonly Action<A, S>[];

/** A model, as `defineModel` gives it. `O` and `A` are the observation and the action that a run's hooks see. */
export interface Model<O = any, A = any> {
  readonly observationSpace?: Space;
  readonly actionSpace?: Space;
  readonly spec?: Spec;
  readonly chunk?: number;
  predict(observation: any, episode: Episode): MaybePromise<any>;
  onEpisodeEnd?(episode: { id: string }): MaybePromise<void>;
  /** @internal Never set. It carries `O` and `A` to the types of `run`'s hooks. */
  readonly _types?: (observation: O, action: A) => void;
}

/**
 * Describe a model. It says either which spaces it was written for, or in a `spec` what it reads and
 * writes. One with a spec runs on any environment whose values have the roles it needs.
 *
 * `predict` answers one action. With `chunk`, it answers a list of that many, the next one first. It may
 * be `async`: with several copies of an environment, every observation is asked for at once.
 */
export function defineModel<
  const O extends Space = never,
  const A extends Space = never,
  const S extends Spec = never,
  const N extends number = never,
>(model: {
  observationSpace?: O;
  actionSpace?: A;
  spec?: S;
  /** How many actions one answer holds. */
  chunk?: N;
  predict(observation: Observation<O, S>, episode: Episode): MaybePromise<Answer<A, S, N>>;
  /** Forget what you kept for an episode. */
  onEpisodeEnd?(episode: { id: string }): MaybePromise<void>;
}): Model<
  IsMissing<S> extends true ? Received<O> : unknown,
  IsMissing<S> extends true ? Received<A> : Float32Array | Float64Array
> {
  const { spec, observationSpace, actionSpace, chunk } = model;
  const hasSpaces = observationSpace !== undefined && actionSpace !== undefined;
  if (hasSpaces === (spec !== undefined))
    throw new TypeError("a model has a spec, or an observationSpace and an actionSpace");
  if (chunk !== undefined && (!Number.isInteger(chunk) || chunk < 1))
    throw new RangeError(`chunk is ${chunk}: how many actions one answer holds`);
  return model;
}

/** The model as the addon takes it. `onError` gets what its functions throw. */
export function nativeModel(model: Model, onError: (error: unknown) => void): NativeModel {
  const { spec, observationSpace, actionSpace, chunk, onEpisodeEnd } = model;
  const form = actionSpace && actionForm(actionSpace);
  const toWire = (action: unknown, path: string) =>
    form ? form.toWire(action, path) : joinOutput(spec!.output, action, path);

  async function answer({
    observation,
    episode: id,
    seed,
    asked,
  }: Parameters<NativeModel["predict"]>[0][number]) {
    const answered = await model.predict(observation, { id, seed, asked });
    if (!chunk) return toWire(answered, "action");
    if (!Array.isArray(answered) || answered.length !== chunk)
      throw new TypeError(`predict answers a list of ${chunk} actions, as its chunk says`);
    return answered.map((action, i) => toWire(action, `action ${i}`));
  }
  return {
    spec: spec && specJson(spec),
    observationSpace: observationSpace && JSON.stringify(spaceJson(observationSpace)),
    actionSpace: form && JSON.stringify(form.json),
    chunk,
    predict: toNativeCallback(onError, (observations) => Promise.all(observations.map(answer))),
    episodeEnd: onEpisodeEnd && toNativeCallback(onError, (id) => onEpisodeEnd.call(model, { id })),
  };
}
