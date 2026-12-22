// Checks of what a program gave, so that a wrong value is named here and not deep in the library.

/** What `value` is, for an error that names it. */
function show(value: unknown): string {
  if (value === undefined) return "missing";
  if (typeof value === "string") return value.length > 40 ? "a long string" : JSON.stringify(value);
  if (typeof value === "function") return "a function";
  if (typeof value !== "object" || value === null) return String(value);
  if (Array.isArray(value)) return "a list";
  const { name = "object" } = value.constructor ?? {};
  return name === "Object" ? "an object" : `${/^[AEIOU]/i.test(name) ? "an" : "a"} ${name}`;
}

/** The error for a `value` that is not what `what` takes. */
export const refusal = (what: string, value: unknown, takes: string, Kind = TypeError): Error =>
  new Kind(`${what} is ${show(value)}, and takes ${takes}`);

/** Refuses all but a value of `type`, and a number that is not finite. */
export function checkType(
  what: string,
  value: unknown,
  type: "number" | "string" | "boolean" | "function",
): void {
  if (typeof value !== type) throw refusal(what, value, `a ${type}`);
  if (type === "number" && !Number.isFinite(value))
    throw refusal(what, value, "a finite number", RangeError);
}

/** Refuses all but a whole number, from `least` to `most` where they are given. */
export function checkWhole(what: string, value: unknown, least = -Infinity, most = Infinity): void {
  checkType(what, value, "number");
  if (Number.isSafeInteger(value) && (value as number) >= least && (value as number) <= most)
    return;
  const range =
    (least > -Infinity ? ` from ${least}` : "") + (most < Infinity ? ` to ${most}` : "");
  throw refusal(what, value, `a whole number${range}`, RangeError);
}

export function checkPositive(what: string, value: unknown): void {
  checkType(what, value, "number");
  if ((value as number) <= 0) throw refusal(what, value, "a number above 0", RangeError);
}

/** Refuses all but an object that has no other names than `names`. */
export function checkNames(what: string, value: unknown, names: readonly string[]): void {
  if (typeof value !== "object" || value === null)
    throw refusal(what, value, `an object with ${names.join(", ")}`);
  for (const name in value)
    if (!names.includes(name))
      throw new TypeError(
        `${what} has ${name}, which is ${show((value as any)[name])}, and takes only ${names.join(", ")}`,
      );
}

/** Refuses what has no form in another language, such as a function or a `Date`, anywhere in `value`. */
export function checkPlain(what: string, value: unknown, depth = 0): void {
  if (depth > 32) throw new TypeError(`${what.split(".")[0]} contains itself`);
  const isObject = typeof value === "object" && value !== null && !ArrayBuffer.isView(value);
  const names = isObject ? Object.keys(value) : [];
  const isEmpty = isObject && names.length === 0 && !Array.isArray(value);
  if (
    typeof value === "function" ||
    typeof value === "symbol" ||
    (typeof value === "bigint" && BigInt.asIntN(64, value) !== value) ||
    (isEmpty && ![Object.prototype, null].includes(Object.getPrototypeOf(value)))
  )
    throw refusal(what, value, "numbers, strings, booleans, lists and plain objects");
  for (const name of names) checkPlain(`${what}.${name}`, (value as any)[name], depth + 1);
}
