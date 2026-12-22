import type { Arrays, DType, Lengths, Sized } from "./arrays.js";
import { refuseNaN, toArray } from "./arrays.js";
import {
  type ActionPart,
  type ImageOptions,
  type Range,
  type Rotation,
  type SizeOf,
  type StateOptions,
  type StateRole,
  actionJson,
  sizeOf,
} from "./roles.js";
import { snakeCase } from "./snake-case.js";

/** An image that a model reads. A role of your own needs `type: 'image'`. */
export type ImageInput = ({ role: `image/${string}` } | { type: "image"; role: `x/${string}` }) &
  ImageOptions & {
    height?: number;
    width?: number;
    dtype?: DType;
    /** Maps 0 to 255 onto 0 to 1, or onto a range of your own. */
    normalize?: boolean | Range;
    /** What to do about another aspect ratio. */
    fit?: "stretch" | "crop" | "pad";
    allowUpscale?: boolean;
    resample?: string;
    /** How many of the latest images it wants, as a new first axis. */
    stack?: number;
  };
export interface StateInput extends StateOptions {
  role: StateRole;
  dim?: number;
  encoding?: Rotation;
  scale?: number;
  offset?: number;
  /** Use `fill` when the environment has no such value. */
  optional?: boolean;
  fill?: number;
}
export type TextInput = ({ role: `text/${string}` } | { type: "text"; role: `x/${string}` }) & {
  fill?: string;
};
/** An input in the form that specs have in every language, for what the short forms cannot say. */
export interface FullInput {
  type: "state" | "custom";
  [option: string]: unknown;
}

type Leaf = ImageInput | TextInput | StateInput | readonly StateInput[] | FullInput;
type LeafOrNamed<T> = T | { readonly [name: string]: T };
/** One input, or inputs by name. A list of states is one array that joins them. */
export type Input = LeafOrNamed<LeafOrNamed<Leaf>>;
/** One part, parts by name, or `parts` that share one array. */
export type Output =
  | ActionPart
  | { readonly [name: string]: ActionPart }
  | { parts: readonly ActionPart[]; clip?: Range };

/** What a model reads and writes, by role. */
export interface Spec {
  input: Input;
  output: Output;
  /** Conversions that a spec has to allow by name, such as `flip_gripper`. */
  allow?: readonly string[];
}

type TotalSize<Parts, Total extends 0[] = []> = Parts extends readonly [infer First, ...infer Rest]
  ? SizeOf<First> extends infer N extends keyof Lengths
    ? TotalSize<Rest, [...Total, ...Lengths[N]]>
    : number
  : Parts extends readonly []
    ? Total["length"]
    : number;

/** What `predict` receives for an input. */
export type InputValue<I> = I extends FullInput
  ? unknown
  : I extends readonly StateInput[]
    ? Sized<Float32Array, TotalSize<I>>
    : I extends TextInput
      ? string
      : I extends ImageInput
        ? I extends { dtype: infer D extends DType }
          ? Arrays[D]
          : Uint8Array
        : I extends { role: string }
          ? Sized<Float32Array, SizeOf<I>>
          : { readonly [Name in keyof I]: InputValue<I[Name]> };

type Numbers = Float32Array | readonly number[];
/** What `predict` answers for an output. */
export type OutputValue<O> = O extends { role: string } | { parts: unknown }
  ? Numbers
  : { readonly [Name in keyof O]: Numbers };

const isOnePart = (output: Output): output is ActionPart =>
  "role" in output && typeof output.role === "string";
const isParts = (output: Output): output is { parts: readonly ActionPart[]; clip?: Range } =>
  Array.isArray((output as { parts?: unknown }).parts);

/** Checks an action of `output`, and joins it into the one array that a spec's action is. */
export function joinOutput(output: Output, action: unknown, path: string): Float32Array {
  const flat = (value: unknown, parts: readonly ActionPart[], at: string) =>
    refuseNaN(
      at,
      toArray(
        at,
        value,
        "float32",
        parts.reduce((size, part) => size + sizeOf(part), 0),
      ),
    ) as Float32Array;
  if (isOnePart(output)) return flat(action, [output], path);
  if (isParts(output)) return flat(action, output.parts, path);
  const named = action as Record<string, unknown> | null | undefined;
  return Float32Array.from(
    Object.entries(output).flatMap(([name, part]) => [
      ...flat(named?.[name], [part], `${path}.${name}`),
    ]),
  );
}

function outputJson(output: Output): object {
  if (isOnePart(output)) return actionJson([output]);
  if (isParts(output)) return actionJson(output.parts, output.clip);
  return actionJson(Object.values(output));
}

function inputJson(input: Input): unknown {
  if (Array.isArray(input)) return { type: "state", components: input.map(snakeCase) };
  if ("type" in input && typeof input.type === "string") return snakeCase(input);
  if (!("role" in input && typeof input.role === "string")) {
    return Object.fromEntries(
      Object.entries(input).map(([name, one]) => [name, inputJson(one as Input)]),
    );
  }
  if (input.role.startsWith("image/")) return { type: "image", ...snakeCase(input) };
  if (input.role.startsWith("text/")) return { type: "text", ...snakeCase(input) };
  return { type: "state", components: [snakeCase(input)] };
}

export const specJson = ({ input, output, allow }: Spec) =>
  JSON.stringify({ input: inputJson(input), output: outputJson(output), allow });
