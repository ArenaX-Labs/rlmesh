import { addon } from './addon.js';

export type TypedArray =
  | Uint8Array | Uint16Array | Uint32Array | BigUint64Array | Int8Array | Int16Array | Int32Array | BigInt64Array
  | Float32Array | Float64Array;
/** What a numeric field takes: a typed array, an array of numbers, or one number. */
export type Numbers = TypedArray | ArrayLike<number> | number | boolean;

type Ctor = { new (n: number): TypedArray; new (b: ArrayBufferLike, at: number, n: number): TypedArray; BYTES_PER_ELEMENT: number };
const Float16 = (globalThis as { Float16Array?: unknown }).Float16Array as Ctor | undefined;
const CTORS = {
  uint8: Uint8Array, bool: Uint8Array, uint16: Uint16Array, uint32: Uint32Array, uint64: BigUint64Array,
  int8: Int8Array, int16: Int16Array, int32: Int32Array, int64: BigInt64Array,
  float16: Float16 ?? Uint16Array, float32: Float32Array, float64: Float64Array,
} as unknown as Record<string, Ctor>;
const isFloat = (dtype: string) => dtype.startsWith('float');

/** Native bytes as the typed array of `dtype` (`float16` as its bits where there is no `Float16Array`). */
export function view(dtype: string, data: Uint8Array): TypedArray {
  const Type = CTORS[dtype]!;
  const at = data.byteOffset % Type.BYTES_PER_ELEMENT ? data.slice() : data;
  return new Type(at.buffer, at.byteOffset, at.byteLength / Type.BYTES_PER_ELEMENT);
}

/** `values` as the packed bytes of `elements` `dtype`s. A number an integer dtype cannot hold is refused, never rounded or wrapped. */
export function pack(what: string, values: Numbers, dtype: string, elements: number): Uint8Array {
  const Type = CTORS[dtype]!;
  const given = typeof values === 'number' || typeof values === 'boolean' ? [Number(values)] : values;
  if (given.length !== elements) throw new RangeError(`${what}: ${given.length} elements, the part declares ${elements}`);
  let out = given as TypedArray;
  if (!(given instanceof Type)) {
    if (dtype === 'float16' && !Float16) return addon().float16Bytes(Float64Array.from(given as ArrayLike<number>, Number));
    out = new Type(elements);
    const big = dtype.endsWith('int64');
    for (let i = 0; i < elements; i++) {
      const x = given[i]!;
      if (!isFloat(dtype) && !Number.isInteger(Number(x))) throw new RangeError(`${what}: ${x} is not a whole number`);
      (out as any)[i] = big ? BigInt(x) : Number(x);
      if (!isFloat(dtype) && out[i] != x) throw new RangeError(`${what}: ${x} does not fit ${dtype}`);
    }
  }
  return new Uint8Array(out.buffer, out.byteOffset, out.byteLength);
}
