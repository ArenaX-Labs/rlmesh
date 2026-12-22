import { addon } from "./addon.js";

export type TypedArray =
  | Uint8Array
  | Uint16Array
  | Uint32Array
  | BigUint64Array
  | Int8Array
  | Int16Array
  | Int32Array
  | BigInt64Array
  | Float32Array
  | Float64Array;
/** What a numeric field takes: a typed array, an array of numbers, or one number. */
export type Numbers = TypedArray | ArrayLike<number> | number | boolean;

/** The array that holds each dtype. */
export interface Arrays {
  uint8: Uint8Array;
  int8: Int8Array;
  uint16: Uint16Array;
  int16: Int16Array;
  uint32: Uint32Array;
  int32: Int32Array;
  uint64: BigUint64Array;
  int64: BigInt64Array;
  float32: Float32Array;
  float64: Float64Array;
}
export type DType = keyof Arrays;

/**
 * The lengths that types follow, each as a tuple to count with. A table, because TypeScript gives up on
 * counting inside the types that use it. A longer array is a plain one.
 */
export interface Lengths {
  1: [0];
  2: [0, 0];
  3: [0, 0, 0];
  4: [0, 0, 0, 0];
  5: [0, 0, 0, 0, 0];
  6: [0, 0, 0, 0, 0, 0];
  7: [0, 0, 0, 0, 0, 0, 0];
  8: [0, 0, 0, 0, 0, 0, 0, 0];
  9: [0, 0, 0, 0, 0, 0, 0, 0, 0];
  10: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  11: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  12: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  13: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  14: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  15: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  16: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
}
/** An array whose length a description fixes: `values[0]` is a number, and reading past the end is not. */
export type Sized<A, N> = N extends keyof Lengths
  ? A & { readonly [I in keyof Lengths[N] & `${number}`]: number }
  : A;

type Constructor = {
  new (n: number): TypedArray;
  new (b: ArrayBufferLike, at: number, n: number): TypedArray;
  BYTES_PER_ELEMENT: number;
};
const Float16 = (globalThis as { Float16Array?: unknown }).Float16Array as Constructor | undefined;
const CONSTRUCTORS = {
  uint8: Uint8Array,
  bool: Uint8Array,
  uint16: Uint16Array,
  uint32: Uint32Array,
  uint64: BigUint64Array,
  int8: Int8Array,
  int16: Int16Array,
  int32: Int32Array,
  int64: BigInt64Array,
  float16: Float16 ?? Uint16Array,
  float32: Float32Array,
  float64: Float64Array,
} as unknown as Record<string, Constructor>;
const isFloat = (dtype: string) => dtype.startsWith("float");

/** The addon's bytes as the typed array of `dtype` (`float16` as its bits where there is no `Float16Array`). */
export function fromBytes(dtype: string, bytes: Uint8Array): TypedArray {
  const Type = CONSTRUCTORS[dtype]!;
  const aligned = bytes.byteOffset % Type.BYTES_PER_ELEMENT === 0 ? bytes : bytes.slice();
  return new Type(aligned.buffer, aligned.byteOffset, aligned.byteLength / Type.BYTES_PER_ELEMENT);
}

const isNumberList = (value: unknown): value is TypedArray | ArrayLike<number> =>
  Array.isArray(value) || (ArrayBuffer.isView(value) && "length" in value);

/** `given` as an array of `elements` `dtype`s. A number that an integer dtype cannot hold is refused, never rounded or wrapped. */
export function toArray(what: string, given: unknown, dtype: string, elements: number): TypedArray {
  if (!isNumberList(given))
    throw new TypeError(
      `${what} is ${given === undefined ? "missing" : `a ${typeof given}`}, and takes numbers`,
    );
  if (given.length !== elements)
    throw new RangeError(`${what} has ${given.length} numbers, not ${elements}`);
  const Type = CONSTRUCTORS[dtype]!;
  if (given instanceof Type) return given;
  const out = new Type(elements);
  const big = dtype.endsWith("int64");
  for (let i = 0; i < elements; i++) {
    const x = given[i];
    if (typeof x !== "number" && typeof x !== "bigint" && typeof x !== "boolean")
      throw new TypeError(`${what}[${i}] is ${typeof x}, not a number`);
    if (!isFloat(dtype) && !Number.isInteger(Number(x)))
      throw new RangeError(`${what}[${i}] is ${x}, not a whole number`);
    (out as any)[i] = big ? BigInt(x) : Number(x);
    if (!isFloat(dtype) && out[i] != x)
      throw new RangeError(`${what}[${i}] is ${x}, which does not fit ${dtype}`);
  }
  return out;
}

/** `values` as the packed bytes of `elements` `dtype`s. */
export function toBytes(
  what: string,
  values: Numbers,
  dtype: string,
  elements: number,
): Uint8Array {
  const given =
    typeof values === "number" || typeof values === "boolean" ? [Number(values)] : values;
  if (dtype === "float16" && !Float16 && !(given instanceof Uint16Array)) {
    if (given.length !== elements)
      throw new RangeError(`${what} has ${given.length} numbers, not ${elements}`);
    return addon().float16Bytes(Float64Array.from(given as ArrayLike<number>, Number));
  }
  const out = toArray(what, given, dtype, elements);
  return new Uint8Array(out.buffer, out.byteOffset, out.byteLength);
}

/** Refuses a list with a `NaN` in it, which no space holds. */
export function refuseNaN(what: string, numbers: TypedArray): TypedArray {
  const at =
    numbers instanceof Float32Array || numbers instanceof Float64Array
      ? numbers.findIndex(Number.isNaN)
      : -1;
  if (at >= 0) throw new RangeError(`${what}[${at}] is NaN`);
  return numbers;
}
