import { answering, type Failure, type Maybe } from './call.js';
import type { Arrays, DType, Lengths, Sized } from './arrays.js';
import { toArray } from './arrays.js';
import type { NativeModel } from './addon.js';
import { type FullInput, type ImageInput, type SizeOf, type Spec, type StateInput, type TextInput, sizeOf, specJson } from './meaning.js';
import { type Given, type Received, type Space, arrange, spaceJson } from './spaces.js';

/** The episode that an observation is from. */
export interface Episode {
  readonly id: string;
  readonly seed?: number;
  /** How many times the model answered in this episode before: 0 at its start. */
  readonly asked: number;
}

type Sum<Parts, Total extends 0[] = []> =
  Parts extends readonly [infer First, ...infer Rest] ? (SizeOf<First> extends infer N extends keyof Lengths ? Sum<Rest, [...Total, ...Lengths[N]]> : number)
  : Parts extends readonly [] ? Total['length']
  : number;
type Read<I> =
  I extends FullInput ? unknown
  : I extends readonly StateInput[] ? Sized<Float32Array, Sum<I>>
  : I extends TextInput & { role: `text/${string}` } ? string
  : I extends ImageInput & { role: `image/${string}` } ? (I extends { dtype: infer D extends DType } ? Arrays[D] : Uint8Array)
  : I extends { role: string } ? Sized<Float32Array, SizeOf<I>>
  : { readonly [K in keyof I]: Read<I[K]> };

type Observation<O, S> = [S] extends [never] ? Received<O> : S extends Spec ? Read<S['input']> : never;
type Action<A, S> = [S] extends [never] ? Given<A> : Float32Array | readonly number[];
type Answer<A, S, N> = [N] extends [never] ? Action<A, S> : readonly Action<A, S>[];

/** A model, as `defineModel` gives it. `O` and `A` are the observation and the action as a run's hooks see them. */
export interface Model<O = any, A = any> {
  readonly observationSpace?: Space;
  readonly actionSpace?: Space;
  readonly spec?: Spec;
  readonly chunk?: number;
  predict(observation: any, episode: Episode): Maybe<any>;
  onEpisodeEnd?(episode: { id: string }): Maybe<void>;
  /** @internal */
  readonly seen?: (observation: O, action: A) => void;
}

/**
 * Describe a model. It says either which spaces it was written for, or in a `spec` what it reads and
 * writes. One with a spec runs on any environment whose values have the roles it needs.
 *
 * `predict` answers one action. With `chunk`, it answers a list of that many, the next one first. It may
 * be `async`: with several copies of an environment, every observation is asked for at once.
 */
export function defineModel<const O extends Space = never, const A extends Space = never, const S extends Spec = never, const N extends number = never>(model: {
  observationSpace?: O;
  actionSpace?: A;
  spec?: S;
  /** How many actions one answer holds. */
  chunk?: N;
  predict(observation: Observation<O, S>, episode: Episode): Maybe<Answer<A, S, N>>;
  /** Forget what you kept for an episode. */
  onEpisodeEnd?(episode: { id: string }): Maybe<void>;
}): Model<[S] extends [never] ? Received<O> : unknown, [S] extends [never] ? Received<A> : Float32Array | Float64Array> {
  if (!model.spec === !(model.observationSpace && model.actionSpace)) throw new TypeError('a model has a spec, or an observationSpace and an actionSpace');
  if (model.chunk !== undefined && !(Number.isInteger(model.chunk) && model.chunk > 0)) throw new RangeError(`chunk is ${model.chunk}: how many actions one answer holds`);
  return model;
}

/** The model as the addon takes it. What its code throws is kept in `failure`. */
export function nativeModel(model: Model, failure: Failure): NativeModel {
  const { spec, observationSpace, actionSpace } = model;
  const outputs = spec && ('parts' in spec.output ? spec.output.parts : [spec.output]);
  const size = outputs?.reduce((total, part) => total + sizeOf(part), 0);
  const action = (value: unknown, path: string) => (actionSpace ? arrange(actionSpace, value, path) : toArray(path, value as ArrayLike<number>, 'float32', size!));

  async function answer({ observation, episode: id, seed, asked }: Parameters<NativeModel['predict']>[0][number]) {
    const episode = { id, seed, asked };
    const answered = await model.predict(observation, episode);
    if (!model.chunk) return action(answered, 'the action');
    if (!Array.isArray(answered) || answered.length !== model.chunk) throw new TypeError(`predict answers a list of ${model.chunk} actions, as its chunk says`);
    return answered.map((one, i) => action(one, `action ${i}`));
  }
  return {
    spec: spec && specJson(spec),
    observationSpace: observationSpace && spaceJson(observationSpace),
    actionSpace: actionSpace && spaceJson(actionSpace),
    chunk: model.chunk,
    predict: answering(failure, (rows) => Promise.all(rows.map(answer))),
    episodeEnd: model.onEpisodeEnd && answering(failure, (id) => model.onEpisodeEnd!({ id })),
  };
}
