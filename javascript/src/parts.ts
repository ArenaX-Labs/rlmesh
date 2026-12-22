import { type DType, type Numbers, type Sized, type TypedArray, checkDType } from "./arrays.js";
import { checkPositive, checkType, checkWhole } from "./check.js";
import type { Range } from "./roles.js";
import { snakeCase } from "./snake-case.js";

interface Published {
  hz: number;
  /** The oldest sample a reader takes, by default. */
  maxAgeMs?: number;
  /** A sentence about the part, for whoever reads the session. */
  doc?: string;
}

/** The lowest and the highest of a field: for all its numbers, or for each. A delta can have a longest step instead. */
type Limit = Range | readonly Range[] | { maxNorm: number };

/** What makes a part commandable: how it is commanded, and what it does when nobody commands it. */
type Commanded<Mode extends string, Field extends string = string> =
  | { command?: undefined }
  | {
      command: Mode;
      /** `stop`, `hold`, or a behaviour of the robot's own firmware by name. */
      safe: "stop" | "hold" | (string & {});
      /** Bounds of the command, by its field. A command outside them is clamped. */
      limits?: { readonly [F in Field]?: Limit };
      /** The rate it takes commands at. Default: `hz`. */
      controlHz?: number;
      /** How long the last command holds before the safe behaviour. */
      holdMaxMs?: number;
      /** The oldest command it takes. */
      maxActionAgeMs?: number;
      /** Parts of one group are commanded one at a time. */
      group?: string;
    };

type JointSet = Published &
  (Commanded<"position", "pos"> | Commanded<"velocity", "vel"> | Commanded<"torque", "effort">) &
  ({ names: readonly string[]; count?: number } | { count: number; names?: undefined }) & {
    /** What it publishes. Default: `pos` and `vel`. */
    fields?: readonly ("pos" | "vel" | "effort")[];
  };

/** One part of a robot, by `kind`. */
export type Part =
  | ({ kind: "joints" | "hand" } & JointSet)
  | ({ kind: "gripper"; widthM?: readonly [number, number] } & Published & Commanded<"position">)
  | ({
      kind: "pose";
      frame: string;
      child: string;
      rotation?: string;
      reference?: string;
    } & Published &
      Commanded<"absolute" | "delta">)
  | ({ kind: "velocity"; frame: string; dof?: "planar" | "spatial" } & Published &
      Commanded<"velocity">)
  | ({ kind: "wrench"; frame: string } & Published & Commanded<"wrench">)
  | ({
      kind: "imu";
      frame: string;
      fields: readonly ("orientation" | "ang_vel" | "lin_acc" | "gravity")[];
    } & Published)
  | ({
      kind: "camera";
      width: number;
      height: number;
      encoding?: "raw" | "jpeg";
      quality?: number;
      frame?: string;
    } & Published)
  | ({ kind: "depth"; width: number; height: number; frame?: string } & Published)
  | ({ kind: "switch" } & Published & Commanded<"set">)
  | ({ kind: "value"; unit?: string } & Published & Commanded<"set">)
  | ({ kind: "tactile"; shape: readonly number[] } & Published)
  | { kind: "text" | "reward" | "success"; doc?: string }
  | ({
      kind: `${string}/${string}`;
      fields: Readonly<Record<string, readonly [dtype: DType | "bool", shape: readonly number[]]>>;
    } & Published &
      Commanded<string>);

/** A part that takes commands. */
export type CommandedPart = Extract<Part, { command: string }>;
export const isCommanded = (part: Part): part is CommandedPart =>
  "command" in part && part.command !== undefined;

/** A robot's parts, by path. */
export type Parts = Readonly<Record<string, Part>>;

/** A robot: its name in a session, and its parts. */
export interface Robot<P extends Parts = Parts> {
  readonly name: string;
  readonly parts: P;
}
type Keys<T> = T extends unknown ? keyof T : never;
/** Refuses an option no part has, such as a misspelt one. */
type Known<P> = { [K in keyof P]: { [O in Exclude<keyof P[K], Keys<Part>>]: never } };

/** Describe a robot once, for the program that is the robot and for the pages that show it. */
export function defineRobot<const P extends Parts>(robot: {
  name: string;
  parts: P & Known<P>;
}): Robot<P> {
  checkType("name", robot.name, "string");
  for (const [path, part] of Object.entries(robot.parts as Parts)) checkPart(path, part);
  return robot;
}

const RATES_AND_TIMES = ["hz", "controlHz", "maxAgeMs", "holdMaxMs", "maxActionAgeMs"];
const COUNTS = ["count", "width", "height"];

/** Checks the numbers of a part. Its session checks the rest when the robot joins. */
function checkPart(path: string, part: Part): void {
  for (const [option, value] of Object.entries(part)) {
    const what = `${path}.${option}`;
    if (value === undefined) continue;
    if (RATES_AND_TIMES.includes(option)) checkPositive(what, value);
    if (COUNTS.includes(option)) checkWhole(what, value, 1);
    if (option === "limits") checkLimits(what, value);
    if (option === "fields" && !Array.isArray(value))
      for (const [name, [dtype]] of Object.entries(value as object))
        checkDType(`the dtype of ${what}.${name}`, dtype);
  }
}

function checkLimits(what: string, limits: object): void {
  for (const [field, limit] of Object.entries(limits) as [string, Limit][]) {
    const ranges = !Array.isArray(limit) ? [] : Array.isArray(limit[0]) ? limit : [limit];
    for (const [low, high] of ranges as Range[])
      if (!(low <= high))
        throw new RangeError(
          `${what}.${field} goes from ${low} to ${high}: the lowest comes first`,
        );
  }
}

/** The parts as a session reads them. Paths, and the fields of a part, keep their names. */
export function partsJson(parts: Parts): string {
  const limitJson = (limit: Limit) => (Array.isArray(limit) ? limit : snakeCase(limit));
  const partJson = (part: Part) => {
    const limits =
      "limits" in part && part.limits
        ? Object.entries(part.limits as Record<string, Limit>)
        : undefined;
    return {
      ...snakeCase(part),
      limits:
        limits && Object.fromEntries(limits.map(([field, limit]) => [field, limitJson(limit)])),
    };
  };
  return JSON.stringify(
    Object.fromEntries(Object.entries(parts).map(([path, part]) => [path, partJson(part)])),
  );
}

/** The names of the values that a part of several has. */
export type Fields<P> = P extends { kind: "joints" | "hand" }
  ? P extends { fields: readonly (infer F extends string)[] }
    ? F
    : "pos" | "vel"
  : P extends { kind: "imu"; fields: readonly (infer F extends string)[] }
    ? F
    : P extends { kind: "pose" }
      ? "pos" | "rot"
      : P extends { kind: "velocity" }
        ? "linear" | "angular"
        : P extends { kind: "wrench" }
          ? "force" | "torque"
          : P extends { kind: `${string}/${string}`; fields: infer F }
            ? keyof F & string
            : never;
type IsUnion<T, U = T> = T extends U ? ([U] extends [T] ? false : true) : never;

/** One sample of a part: its value, or its values by field when it has several. */
export type PartSample<P extends Part> = P extends { kind: "text" }
  ? string
  : P extends { kind: "camera" }
    ? Uint8Array
    : [Fields<P>] extends [never]
      ? Numbers
      : IsUnion<Fields<P>> extends true
        ? Record<Fields<P>, Numbers>
        : Numbers | Record<Fields<P>, Numbers>;

/** How many joints a part has, where its description says. */
export type JointsOf<P> = P extends { names: infer Names extends readonly string[] }
  ? Names["length"]
  : P extends { count: infer Count }
    ? Count
    : number;
/** A command as the robot receives it: what `read` gives, as arrays. */
export type CommandOf<P extends Part> = P extends { kind: "pose" | "velocity" | "wrench" }
  ? Record<Fields<P>, Float32Array<ArrayBuffer>>
  : P extends { kind: "joints" | "hand" }
    ? Sized<Float32Array<ArrayBuffer>, JointsOf<P>>
    : P extends { kind: "gripper" | "value" }
      ? number
      : P extends { kind: "switch" }
        ? boolean
        : TypedArray | Record<string, TypedArray>;

/** The value of a command, from its fields: one number, one boolean, an array, or arrays by field. */
export function commandValue(kind: string, fields: [name: string, numbers: TypedArray][]): unknown {
  if (fields.length > 1) return Object.fromEntries(fields);
  const [, numbers] = fields[0]!;
  if (kind === "switch") return numbers[0] === 1;
  return kind === "gripper" || kind === "value" ? numbers[0] : numbers;
}

/** Whether a value is an object of values by field, and not one array. */
export const isByField = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" &&
  value !== null &&
  !ArrayBuffer.isView(value) &&
  !Array.isArray(value);

/** The paths of the parts that take commands. */
export type CommandedPath<P extends Parts> = {
  [K in keyof P]: P[K] extends { command: string } ? K : never;
}[keyof P] &
  string;
