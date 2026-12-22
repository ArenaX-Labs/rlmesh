import { type Arrays, type DType, type Sized, toArray } from './arrays.js';
import { type BoxMeaning, type ActionPart, type Output, type StateRole, type TextRole, actionJson, sizeOf, snake } from './meaning.js';

export interface Box<D extends DType = DType, S extends readonly number[] = readonly number[]> {
  readonly type: 'box';
  readonly low: number;
  readonly high: number;
  readonly shape: S;
  readonly dtype: D;
  readonly meaning: BoxMeaning;
}
export interface Discrete { readonly type: 'discrete'; readonly n: number; readonly role?: StateRole }
export interface Text { readonly type: 'text'; readonly maxLength: number; readonly role?: TextRole }
type Tree<T> = T | { readonly [name: string]: T } | readonly T[];
/** What a value may be. A plain object of spaces is the space of such objects, and a list of them the space of such lists. */
export type Space = Tree<Tree<Tree<Box | Discrete | Text>>>;

function box<const S extends readonly number[]>(low: number, high: number, shape: S, meaning?: { dtype?: undefined } & BoxMeaning): Box<'float32', S>;
function box<const S extends readonly number[], const D extends DType>(low: number, high: number, shape: S, meaning: { dtype: D } & BoxMeaning): Box<D, S>;
function box(low: number, high: number, shape: readonly number[], options: { dtype?: DType } & BoxMeaning = {}): Box {
  const { dtype = 'float32', ...meaning } = options;
  return { type: 'box', low, high, shape, dtype, meaning };
}

/** Builds the spaces of an environment. Each may say what its values mean, for models that go by meaning. */
export const spaces = {
  /** Numbers from `low` to `high`, `float32` unless you say otherwise. An image is `[height, width, 3]` of `uint8`. */
  box,
  /** One of `n` choices, from 0. */
  discrete: (n: number, meaning: { role?: StateRole } = {}): Discrete => ({ type: 'discrete', n, ...meaning }),
  /** A string of at most `maxLength` characters. */
  text: (maxLength: number, meaning: { role?: TextRole } = {}): Text => ({ type: 'text', maxLength, ...meaning }),
};

type Big = 'int64' | 'uint64';
/** A value of a space, as your code receives it. */
export type Received<S> =
  S extends Box<infer D, infer Shape> ? (Shape extends readonly [infer N extends number] ? (D extends Big ? Arrays[D] : Sized<Arrays[D], N>) : Arrays[D])
  : S extends Discrete ? number
  : S extends Text ? string
  : S extends object ? { readonly [K in keyof S]: Received<S[K]> }
  : never;
/** A value of a space, as your code gives it. */
export type Given<S> =
  S extends Box<infer D> ? Arrays[D] | (D extends Big ? never : readonly number[])
  : S extends Discrete ? number
  : S extends Text ? string
  : S extends object ? { readonly [K in keyof S]: Given<S[K]> }
  : never;

const isLeaf = (space: Space): space is Box | Discrete | Text => 'type' in space && typeof space.type === 'string';
const elements = (shape: readonly number[]) => shape.reduce((product, n) => product * n, 1);
const describe = (value: unknown) => (value === undefined ? 'missing' : value === null ? 'null' : `a ${typeof value}`);

/** Checks what a program gave for `space` and arranges it for the addon. `path` names it in an error. */
export function arrange(space: Space, value: unknown, path: string): unknown {
  if (!isLeaf(space)) {
    if (typeof value !== 'object' || value === null) throw new TypeError(`${path} is ${describe(value)}, and its space has ${Object.keys(space).join(', ')}`);
    const extra = Object.keys(value).find((name) => !(name in space));
    if (extra !== undefined) throw new TypeError(`${path}.${extra} is not in the space, which has ${Object.keys(space).join(', ')}`);
    const arranged = Object.entries(space).map(([name, child]) => [name, arrange(child, (value as Record<string, unknown>)[name], `${path}.${name}`)] as const);
    return Array.isArray(space) ? arranged.map(([, one]) => one) : Object.fromEntries(arranged);
  }
  if (space.type === 'box') {
    if (!Array.isArray(value) && !ArrayBuffer.isView(value)) throw new TypeError(`${path} is ${describe(value)}, and its space takes numbers`);
    return toArray(path, value as ArrayLike<number>, space.dtype, elements(space.shape));
  }
  if (space.type === 'text') {
    if (typeof value !== 'string') throw new TypeError(`${path} is ${describe(value)}, and its space takes a string`);
    return value;
  }
  if (typeof value !== 'number') throw new TypeError(`${path} is ${describe(value)}, and its space takes a number`);
  if (!(Number.isInteger(value) && value >= 0 && value < space.n)) throw new RangeError(`${path} is ${value}, and its space has the choices 0 to ${space.n - 1}`);
  return value;
}

// As JSON -----------------------------------------------------------------------------------------

function kindJson(space: Space): object {
  if (Array.isArray(space)) return { kind: 'tuple', shape: [], details: { spaces: space.map(kindJson) } };
  if (!isLeaf(space)) {
    const children = Object.entries(space).map(([name, child]) => [name, kindJson(child)] as const);
    return { kind: 'dict', shape: [], details: { keys: Object.keys(space), spaces: Object.fromEntries(children) } };
  }
  if (space.type === 'discrete') return { kind: 'discrete', shape: [], dtype: 'int64', details: { n: space.n, start: 0 } };
  if (space.type === 'text') return { kind: 'text', shape: [], dtype: 'uint8', details: { min_length: 0, max_length: space.maxLength, charset: '' } };
  const bounds = space.dtype.startsWith('float') ? { bounds_kind: 'uniform', low: space.low, high: space.high } : { bounds_kind: 'typed_uniform', low: [space.low], high: [space.high] };
  return { kind: 'box', shape: space.shape, dtype: space.dtype, details: bounds };
}
export const spaceJson = (space: Space) => JSON.stringify(kindJson(space));

function tagJson(space: Space): object | undefined {
  if (Array.isArray(space)) return space.some(tagJson) ? space.map((child) => tagJson(child) ?? {}) : undefined;
  if (!isLeaf(space)) {
    const tagged = Object.entries(space).flatMap(([name, child]) => { const tag = tagJson(child); return tag ? [[name, tag] as const] : []; });
    return tagged.length ? Object.fromEntries(tagged) : undefined;
  }
  if (space.type === 'text') return space.role && { type: 'text', role: space.role };
  if (space.type === 'discrete') return space.role && { type: 'state', role: space.role };
  const { meaning } = space;
  if (meaning.parts) return { type: 'split', fields: meaning.parts.map((part) => ({ ...snake(part), dim: sizeOf(part) })) };
  if (!meaning.role) return undefined;
  const image = meaning.role.startsWith('image/') || (meaning.role.startsWith('x/') && space.shape.length === 3);
  return { type: image ? 'image' : 'state', ...snake(meaning) };
}

/** What the environment's values mean, as its contract carries it. None when no space says. */
export function tagsJson(observationSpace: Space, actionSpace: Space): string | undefined {
  const observation = tagJson(observationSpace);
  const action = 'meaning' in actionSpace ? (actionSpace as Box).meaning : {};
  if (!observation && !action.role && !action.parts) return undefined;
  if (!action.role && !action.parts) throw new TypeError('the observation has roles, and the action has none: give it a role, or parts');
  const output = action.role ? { ...action, dim: elements((actionSpace as Box).shape) } as ActionPart : action;
  return JSON.stringify({ observation: observation ?? {}, action: actionJson(output as Output) });
}
