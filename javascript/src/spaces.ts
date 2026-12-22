import { type Arrays, type DType, type Sized, refuseNaN, toArray } from "./arrays.js";
import type { BoxMeaning, StateRole, TextRole } from "./roles.js";

export interface Box<D extends DType = DType, S extends readonly number[] = readonly number[]> {
  readonly type: "box";
  readonly low: number;
  readonly high: number;
  readonly shape: S;
  readonly dtype: D;
  readonly meaning: BoxMeaning;
}
export interface Discrete {
  readonly type: "discrete";
  readonly n: number;
  readonly role?: StateRole;
}
export interface Text {
  readonly type: "text";
  readonly maxLength: number;
  readonly role?: TextRole;
}
type LeafOrGroup<T> = T | { readonly [name: string]: T } | readonly T[];
/**
 * What a value may be. A plain object of spaces is the space of such objects, and a list of them the
 * space of such lists. They nest three deep: TypeScript gives up on a type that has no end.
 */
export type Space = LeafOrGroup<LeafOrGroup<LeafOrGroup<Box | Discrete | Text>>>;

function box<const S extends readonly number[]>(
  low: number,
  high: number,
  shape: S,
  options?: { dtype?: undefined } & BoxMeaning,
): Box<"float32", S>;
function box<const S extends readonly number[], const D extends DType>(
  low: number,
  high: number,
  shape: S,
  options: { dtype: D } & BoxMeaning,
): Box<D, S>;
function box(
  low: number,
  high: number,
  shape: readonly number[],
  options: { dtype?: DType } & BoxMeaning = {},
): Box {
  const { dtype = "float32", ...meaning } = options;
  return { type: "box", low, high, shape, dtype, meaning };
}

/** Builds the spaces of an environment. Each can say what its values mean, for models that go by role. */
export const spaces = {
  /** Numbers from `low` to `high`, `float32` unless you say otherwise. An image is `[height, width, 3]` of `uint8`. */
  box,
  /** One of `n` choices, from 0. */
  discrete: (n: number, options: { role?: StateRole } = {}): Discrete => ({
    type: "discrete",
    n,
    ...options,
  }),
  /** A string of at most `maxLength` characters. */
  text: (maxLength: number, options: { role?: TextRole } = {}): Text => ({
    type: "text",
    maxLength,
    ...options,
  }),
};

type BigIntDType = "int64" | "uint64";
/** A value of a space, as your code receives it. */
export type Received<S> =
  S extends Box<infer D, infer Shape>
    ? Shape extends readonly [infer N extends number]
      ? D extends BigIntDType
        ? Arrays[D]
        : Sized<Arrays[D], N>
      : Arrays[D]
    : S extends Discrete
      ? number
      : S extends Text
        ? string
        : S extends object
          ? { readonly [K in keyof S]: Received<S[K]> }
          : never;
/** A value of a space, as your code gives it. */
export type Given<S> =
  S extends Box<infer D>
    ? Arrays[D] | (D extends BigIntDType ? never : readonly number[])
    : S extends Discrete
      ? number
      : S extends Text
        ? string
        : S extends object
          ? { readonly [K in keyof S]: Given<S[K]> }
          : never;

export const isLeaf = (space: Space): space is Box | Discrete | Text =>
  "type" in space && typeof space.type === "string";
export const elementsOf = (shape: readonly number[]) =>
  shape.reduce((product, n) => product * n, 1);

/** What `value` is, for an error that says what its space takes. */
const describe = (value: unknown) =>
  value === undefined ? "missing" : value === null ? "null" : `a ${typeof value}`;

/** Checks what a program gave for `space`, and arranges it for the addon. `path` names it in an error. */
export function arrange(space: Space, value: unknown, path: string): unknown {
  if (!isLeaf(space)) return arrangeGroup(space, value, path);
  if (space.type === "box")
    return refuseNaN(path, toArray(path, value, space.dtype, elementsOf(space.shape)));
  if (space.type === "text") {
    if (typeof value !== "string")
      throw new TypeError(`${path} is ${describe(value)}, and its space takes a string`);
    return value;
  }
  if (typeof value !== "number")
    throw new TypeError(`${path} is ${describe(value)}, and its space takes a number`);
  if (!Number.isInteger(value) || value < 0 || value >= space.n)
    throw new RangeError(`${path} is ${value}, and its space has the choices 0 to ${space.n - 1}`);
  return value;
}

function arrangeGroup(space: object, value: unknown, path: string): unknown {
  const names = Object.keys(space).join(", ");
  if (typeof value !== "object" || value === null)
    throw new TypeError(`${path} is ${describe(value)}, and its space has ${names}`);
  const extra = Object.keys(value).find((name) => !(name in space));
  if (extra !== undefined)
    throw new TypeError(`${path}.${extra} is not in the space, which has ${names}`);
  const given = value as Record<string, unknown>;
  const arranged = Object.entries(space).map(
    ([name, child]) => [name, arrange(child, given[name], `${path}.${name}`)] as const,
  );
  return Array.isArray(space) ? arranged.map(([, one]) => one) : Object.fromEntries(arranged);
}

/** A space in the form that every language of RLMesh reads. */
export function spaceJson(space: Space): object {
  if (Array.isArray(space))
    return { kind: "tuple", shape: [], details: { spaces: space.map(spaceJson) } };
  if (!isLeaf(space)) {
    const children = Object.entries(space).map(
      ([name, child]) => [name, spaceJson(child)] as const,
    );
    return {
      kind: "dict",
      shape: [],
      details: { keys: Object.keys(space), spaces: Object.fromEntries(children) },
    };
  }
  if (space.type === "discrete")
    return { kind: "discrete", shape: [], dtype: "int64", details: { n: space.n, start: 0 } };
  if (space.type === "text")
    return {
      kind: "text",
      shape: [],
      dtype: "uint8",
      details: { min_length: 0, max_length: space.maxLength, charset: "" },
    };
  const { low, high, dtype, shape } = space;
  const bounds = dtype.startsWith("float")
    ? { bounds_kind: "uniform", low, high }
    : { bounds_kind: "typed_uniform", low: [low], high: [high] };
  return { kind: "box", shape, dtype, details: bounds };
}
