import type { DType } from './arrays.js';

/** A role of your own. It matches only another `x/` role with the same name. */
type Own = `x/${string}`;
type FixedStateRole = 'proprio/eef_pos' | 'proprio/eef_wrench' | 'proprio/base_ang_vel' | 'command/base_vel';
type RotationStateRole = 'proprio/eef_rot' | 'proprio/base_rot';
type AnyStateRole = 'proprio/joint_pos' | 'proprio/joint_vel' | 'proprio/gripper' | Own;
type FixedActionRole = 'action/eef_pos' | 'action/delta_eef_pos';
type RotationActionRole = 'action/eef_rot' | 'action/delta_eef_rot';
type AnyActionRole = 'action/joint_pos' | 'action/joint_vel' | 'action/gripper' | Own;

/** What a value means. A role with a size of its own, such as a position, never needs a `dim`. */
export type ImageRole = 'image/primary' | 'image/secondary' | 'image/wrist' | Own;
export type TextRole = 'text/instruction' | Own;
export type StateRole = FixedStateRole | RotationStateRole | AnyStateRole;
export type ActionRole = FixedActionRole | RotationActionRole | AnyActionRole;

/** How many numbers a role has, where that never changes. */
interface RoleSizes {
  'proprio/eef_pos': 3; 'proprio/eef_wrench': 6; 'proprio/base_ang_vel': 3; 'command/base_vel': 3; 'action/eef_pos': 3; 'action/delta_eef_pos': 3;
}
interface RotationSizes { quat_xyzw: 4; quat_wxyz: 4; axis_angle: 3; rot6d: 6; rot6d_rowmajor: 6; euler_xyz: 3; gravity_xyz: 3 }
export type Rotation = keyof RotationSizes;

const ROLE_SIZES: RoleSizes = {
  'proprio/eef_pos': 3, 'proprio/eef_wrench': 6, 'proprio/base_ang_vel': 3, 'command/base_vel': 3, 'action/eef_pos': 3, 'action/delta_eef_pos': 3,
};
const ROTATION_SIZES: RotationSizes = { quat_xyzw: 4, quat_wxyz: 4, axis_angle: 3, rot6d: 6, rot6d_rowmajor: 6, euler_xyz: 3, gravity_xyz: 3 };

type Range = readonly [low: number, high: number];

interface ImageFields { layout?: 'hwc' | 'chw'; upsideDown?: boolean; part?: string }
interface StateFields {
  range?: Range;
  frame?: 'world' | 'robot_base' | 'tool';
  provenance?: 'sensed' | 'estimated' | 'privileged';
  /** The body part it belongs to, such as `left_arm`. */
  part?: string;
  /** One name for each number, in order. */
  labels?: readonly string[];
  /** Which way a larger gripper value goes. */
  polarity?: 'open' | 'close';
}
interface ActionFields extends Omit<StateFields, 'provenance'> {
  /** What a delta is added to: the measured pose, or the last one commanded. */
  reference?: 'current' | 'target';
  /** The size of one unit in SI: `0.05` for steps of 5 cm. */
  unit?: number;
  /** On or off, as a gripper may be. */
  binary?: boolean;
  threshold?: number;
  scale?: number;
  offset?: number;
  axisScale?: readonly number[];
  axisOffset?: readonly number[];
  invert?: boolean;
  clip?: boolean;
  /** `fill` is used when the model has no such action. */
  optional?: boolean;
  fill?: number;
}

type Meant<Fixed extends string, Turned extends string, Rest extends string> = { role: Fixed } | { role: Turned; encoding: Rotation } | { role: Rest };
type Measured<Fixed extends string, Turned extends string, Rest extends string> = { role: Fixed } | { role: Turned; encoding: Rotation } | { role: Rest; dim: number };

/** One of several values that share an array, in order. One with no role is a gap of `dim` numbers. */
export type StatePart = (Measured<FixedStateRole, RotationStateRole, AnyStateRole> & StateFields) | { dim: number; role?: undefined };
export type ActionPart = Measured<FixedActionRole, RotationActionRole, AnyActionRole> & ActionFields;

/** What a box means: one value under a role, or several `parts`. */
export type BoxMeaning =
  | { role?: undefined; parts?: undefined }
  | ({ role: ImageRole; parts?: undefined } & ImageFields)
  | (Meant<FixedStateRole, RotationStateRole, AnyStateRole> & StateFields & { parts?: undefined })
  | (Meant<FixedActionRole, RotationActionRole, AnyActionRole> & ActionFields & { parts?: undefined })
  | { parts: readonly StatePart[]; role?: undefined }
  | { parts: readonly ActionPart[]; /** Bounds for the whole action. */ clip?: Range; role?: undefined };

// What a model reads and writes -------------------------------------------------------------------

export interface ImageInput extends ImageFields {
  role: ImageRole;
  height?: number;
  width?: number;
  dtype?: DType;
  /** Maps 0 to 255 onto 0 to 1, or onto a range of your own. */
  normalize?: boolean | Range;
  /** What to do about another aspect ratio. */
  fit?: 'stretch' | 'crop' | 'pad';
  allowUpscale?: boolean;
  resample?: string;
  /** How many of the latest images it wants, as a new first axis. */
  stack?: number;
}
export interface StateInput extends StateFields {
  role: StateRole;
  dim?: number;
  encoding?: Rotation;
  scale?: number;
  offset?: number;
  optional?: boolean;
  fill?: number;
}
export interface TextInput { role: TextRole; fill?: string }
/** An input in the form that specs have in every language, for what the short form cannot say. */
export interface FullInput { type: 'image' | 'state' | 'text' | 'custom'; [option: string]: unknown }

type Leaf = ImageInput | StateInput | TextInput | readonly StateInput[] | FullInput;
type Tree<T> = T | { readonly [name: string]: T };
/** One input, or inputs by name. A list of states is one array that joins them. */
export type Input = Tree<Tree<Leaf>>;
export type Output = ActionPart | { parts: readonly ActionPart[]; clip?: Range };
export interface Spec {
  input: Input;
  output: Output;
  /** Conversions that a spec has to allow by name, such as `flip_gripper`. */
  allow?: readonly string[];
}

export type SizeOf<P> =
  P extends { role: infer R extends keyof RoleSizes } ? RoleSizes[R]
  : P extends { encoding: infer E extends Rotation } ? RotationSizes[E]
  : P extends { dim: infer D extends number } ? D
  : number;

/** The size of a part. */
export function sizeOf(part: { role?: string; dim?: number; encoding?: Rotation }): number {
  return ROLE_SIZES[part.role as keyof RoleSizes] ?? (part.encoding ? ROTATION_SIZES[part.encoding] : part.dim!);
}

// As JSON -----------------------------------------------------------------------------------------

/** The options of one object as the other languages spell them: `upsideDown` is `upside_down`. */
export function snake(options: object): Record<string, unknown> {
  return Object.fromEntries(Object.entries(options).map(([name, value]) => [name.replace(/[A-Z]/g, (c) => `_${c.toLowerCase()}`), value]));
}

const component = (part: ActionPart) => ({ ...snake(part), dim: sizeOf(part) });

/** An action's parts, as tags and specs hold them. */
export const actionJson = (output: Output) => ('parts' in output ? { components: output.parts.map(component), clip: output.clip } : { components: [component(output)] });

function inputJson(input: Input): unknown {
  if (Array.isArray(input)) return { type: 'state', components: input.map(snake) };
  if ('type' in input && typeof input.type === 'string') return snake(input);
  if (!('role' in input && typeof input.role === 'string')) return Object.fromEntries(Object.entries(input).map(([name, one]) => [name, inputJson(one as Input)]));
  if (input.role.startsWith('image/')) return { type: 'image', ...snake(input) };
  if (input.role.startsWith('text/')) return { type: 'text', ...snake(input) };
  return { type: 'state', components: [snake(input)] };
}

export const specJson = (spec: Spec) => JSON.stringify({ input: inputJson(spec.input), output: actionJson(spec.output), allow: spec.allow });
